/*
 * Mupen64PlusAE, an N64 emulator for the Android platform
 *
 * Copyright (C) 2013 Paul Lamb
 *
 * This file is part of Mupen64PlusAE.
 *
 * Mupen64PlusAE is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 *
 * Mupen64PlusAE is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
 * without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with Mupen64PlusAE. If
 * not, see <http://www.gnu.org/licenses/>.
 *
 * Authors: fzurita
 */
package paulscode.android.mupen64plusae.task;

import android.Manifest;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.job.JobInfo;
import android.app.job.JobParameters;
import android.app.job.JobScheduler;
import android.app.job.JobService;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Binder;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.os.Message;
import android.os.PersistableBundle;
import android.os.Process;
import android.text.TextUtils;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.core.app.ActivityCompat;
import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;
import androidx.documentfile.provider.DocumentFile;

import com.google.api.client.googleapis.json.GoogleJsonResponseException;

import paulscode.android.mupen64plusae.R;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import paulscode.android.mupen64plusae.ActivityHelper;
import paulscode.android.mupen64plusae.persistent.AppData;
import paulscode.android.mupen64plusae.persistent.GlobalPrefs;
import paulscode.android.mupen64plusae.util.DriveServiceHelper;
import paulscode.android.mupen64plusae.util.FileUtil;
import paulscode.android.mupen64plusae.util.GoogleDriveAuthHelper;
import paulscode.android.mupen64plusae.util.GoogleDriveFileHolder;

@SuppressWarnings("FieldCanBeLocal")
public class SyncToGoogleDriveService extends JobService {
    private static final String TAG = "SyncToGoogleDriveService";

    private HandlerThread mHandlerThread;
    private Looper mServiceLooper;
    private ServiceHandler mServiceHandler;

    private final ConcurrentHashMap<Integer, AtomicBoolean> mCancelledJobs = new ConcurrentHashMap<>();
    private final AtomicInteger mActiveJobs = new AtomicInteger(0);
    final static int JOB_ID = 97;

    private AppData mAppData = null;
    private GlobalPrefs mGlobalPrefs = null;

    final static int ONGOING_NOTIFICATION_ID = 1;
    final static String NOTIFICATION_CHANNEL_ID = "CopyFilesServiceChannel";
    final static int NOTIFICATION_ID = 155;

    /**
     * Class used for the client Binder.  Because we know this service always
     * runs in the same process as its clients, we don't need to deal with IPC.
     */
    public class LocalBinder extends Binder {
        public SyncToGoogleDriveService getService() {
            // Return this instance of this class so clients can call public methods
            return SyncToGoogleDriveService.this;
        }
    }

    private DocumentFile getExternalGameFolder(String gameFolderName) {
        if (TextUtils.isEmpty(mGlobalPrefs.externalFileStoragePath)) {
            return null;
        }
        File gameDataFolder = new File(mAppData.gameDataDir);

        DocumentFile sourceLocation = FileUtil.getDocumentFileTree(getApplicationContext(), Uri.parse(mGlobalPrefs.externalFileStoragePath));
        if (sourceLocation != null) {
            sourceLocation = sourceLocation.findFile(gameDataFolder.getName());

            if (sourceLocation != null) {
                sourceLocation = sourceLocation.findFile(gameFolderName);
            }
        }

        return sourceLocation;
    }

    private DocumentFile getExternalFlatGameFolder() {
        if (TextUtils.isEmpty(mGlobalPrefs.externalFileStoragePath)) {
            return null;
        }
        File gameDataFolder = new File(mAppData.gameDataDir);

        DocumentFile sourceLocation = FileUtil.getDocumentFileTree(getApplicationContext(), Uri.parse(mGlobalPrefs.externalFileStoragePath));
        if (sourceLocation != null) {
            sourceLocation = sourceLocation.findFile(gameDataFolder.getName());
        }

        return sourceLocation;
    }

    private DocumentFile getInternalGameFolder(String gameFolderName) {
        File gameDataFolder = new File(mAppData.gameDataDir + "/" + gameFolderName);
        return FileUtil.getDocumentFileTree(getApplicationContext(), Uri.fromFile(gameDataFolder));
    }

    private DocumentFile getInternalFlatGameFolder() {
        File gameDataFolder = new File(mAppData.gameDataDir);
        return FileUtil.getDocumentFileTree(getApplicationContext(), Uri.fromFile(gameDataFolder));
    }

    // Handler that receives messages from the thread
    private final class ServiceHandler extends Handler {
        ServiceHandler(Looper looper) {
            super(looper);
        }

        /**
         * Uploads game save data safely by uploading the new copy first and deleting previous
         * remote copies only after the new upload completes cleanly.
         *
         * @return true if finished (no reschedule needed), false if a transient failure/cancel occurred.
         */
        private boolean backupGameData(DriveServiceHelper driveServiceHelper, String gameFolderName,
                                       String gameGoodName, String gameHeaderName,
                                       AtomicBoolean cancelled) throws IOException {
            DocumentFile sourceData;
            DocumentFile sourceFlatData;
            if (mGlobalPrefs.useExternalStorge) {
                sourceData = getExternalGameFolder(gameFolderName);
                sourceFlatData = getExternalFlatGameFolder();
            } else {
                sourceData = getInternalGameFolder(gameFolderName);
                sourceFlatData = getInternalFlatGameFolder();
            }

            if (sourceData == null || !sourceData.exists() || sourceFlatData == null || !sourceFlatData.exists()) {
                Log.w(TAG, "Unable to retrieve game data folder: " + gameFolderName);
                return true;
            }

            GoogleDriveFileHolder rootDriveFolder = driveServiceHelper.createFolderIfNotExist(getString(R.string.app_name_pro), null);
            if (rootDriveFolder == null || rootDriveFolder.getId() == null) {
                Log.w(TAG, "Unable to create google drive folder");
                return false;
            }

            // Snapshot existing remote IDs before uploading so we only delete them after the new
            // backup succeeds (preventing cloud data loss if network/auth fails mid-upload).
            List<GoogleDriveFileHolder> oldFolders = driveServiceHelper.getExistingFolders(sourceData.getName(), rootDriveFolder.getId());
            Set<String> oldFlatFileIds = new HashSet<>();
            for (GoogleDriveFileHolder file : driveServiceHelper.getExistingFilesStartWith(gameGoodName, rootDriveFolder.getId())) {
                if (file.getId() != null) {
                    oldFlatFileIds.add(file.getId());
                }
            }
            for (GoogleDriveFileHolder file : driveServiceHelper.getExistingFilesStartWith(gameHeaderName, rootDriveFolder.getId())) {
                if (file.getId() != null) {
                    oldFlatFileIds.add(file.getId());
                }
            }

            GoogleDriveFileHolder newFolder = null;
            List<GoogleDriveFileHolder> newFlatFiles = new ArrayList<>();
            try {
                newFolder = driveServiceHelper.uploadFolder(getApplicationContext(), sourceData, rootDriveFolder.getId(), true, cancelled);
                newFlatFiles.addAll(driveServiceHelper.uploadFilesThatStartWith(getApplicationContext(), sourceFlatData, rootDriveFolder.getId(), gameGoodName, cancelled));
                if (!gameHeaderName.equals(gameGoodName)) {
                    newFlatFiles.addAll(driveServiceHelper.uploadFilesThatStartWith(getApplicationContext(), sourceFlatData, rootDriveFolder.getId(), gameHeaderName, cancelled));
                }
            } catch (IOException e) {
                // Clean up partial upload so the previous complete backup stays intact.
                cleanupUploadedItems(driveServiceHelper, newFolder, newFlatFiles);
                throw e;
            }

            // New backup is complete; now remove superseded copies.
            for (GoogleDriveFileHolder oldFolder : oldFolders) {
                if (oldFolder.getId() != null && (newFolder == null || !oldFolder.getId().equals(newFolder.getId()))) {
                    try {
                        driveServiceHelper.deleteFolderFile(oldFolder.getId());
                    } catch (IOException e) {
                        Log.w(TAG, "Failed to delete superseded Drive folder " + oldFolder.getId(), e);
                    }
                }
            }
            for (String oldFileId : oldFlatFileIds) {
                try {
                    driveServiceHelper.deleteFolderFile(oldFileId);
                } catch (IOException e) {
                    Log.w(TAG, "Failed to delete superseded Drive file " + oldFileId, e);
                }
            }

            return true;
        }

        private void cleanupUploadedItems(DriveServiceHelper helper, GoogleDriveFileHolder folder,
                                          List<GoogleDriveFileHolder> flatFiles) {
            if (folder != null && folder.getId() != null) {
                try {
                    helper.deleteFolderFile(folder.getId());
                } catch (IOException cleanupErr) {
                    Log.w(TAG, "Failed to clean up partial Drive folder " + folder.getId(), cleanupErr);
                }
            }
            for (GoogleDriveFileHolder file : flatFiles) {
                if (file != null && file.getId() != null) {
                    try {
                        helper.deleteFolderFile(file.getId());
                    } catch (IOException cleanupErr) {
                        Log.w(TAG, "Failed to clean up partial Drive file " + file.getId(), cleanupErr);
                    }
                }
            }
        }

        @Override
        public void handleMessage(@NonNull Message msg) {
            JobParameters params = (JobParameters) msg.obj;
            if (params == null) {
                return;
            }

            int jobId = params.getJobId();
            AtomicBoolean cancelled = mCancelledJobs.get(jobId);
            if (cancelled == null) {
                cancelled = new AtomicBoolean(false);
            }

            boolean wantsReschedule = false;
            boolean notificationShown = false;
            NotificationManagerCompat notificationManager = NotificationManagerCompat.from(SyncToGoogleDriveService.this);

            try {
                if (cancelled.get()) {
                    wantsReschedule = true;
                    return;
                }

                String accessToken = GoogleDriveAuthHelper.getAccessTokenBlocking(getApplicationContext());
                if (accessToken == null) {
                    Log.w(TAG, "Skipping Google Drive sync: no valid access token");
                    return;
                }

                PersistableBundle extras = params.getExtras();
                String sourceGameDataDirName = extras.getString(ActivityHelper.Keys.FILE_PATH);
                String gameGoodName = extras.getString(ActivityHelper.Keys.ROM_GOOD_NAME);
                String gameHeaderName = extras.getString(ActivityHelper.Keys.ROM_HEADER_NAME);

                if (sourceGameDataDirName == null || gameGoodName == null || gameHeaderName == null) {
                    return;
                }

                initChannels(getApplicationContext());
                NotificationCompat.Builder builder =
                        new NotificationCompat.Builder(getApplicationContext(), NOTIFICATION_CHANNEL_ID)
                                .setSmallIcon(R.drawable.icon)
                                .setContentTitle(getString(R.string.exportGoogleDriveService_exportNotificationTitle))
                                .setContentText(sourceGameDataDirName)
                                .setOngoing(true);
                if (ActivityCompat.checkSelfPermission(SyncToGoogleDriveService.this, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED) {
                    notificationManager.notify(NOTIFICATION_ID, builder.build());
                    notificationShown = true;
                }

                Log.d(TAG, "backing up: " + sourceGameDataDirName);
                boolean finished = runBackupWithTokenRetry(accessToken, sourceGameDataDirName, gameGoodName, gameHeaderName, cancelled);
                if (finished) {
                    Log.d(TAG, "done backing up: " + sourceGameDataDirName);
                } else {
                    wantsReschedule = true;
                }
            } finally {
                mCancelledJobs.remove(jobId, cancelled);
                if (mActiveJobs.decrementAndGet() <= 0) {
                    mActiveJobs.set(0);
                    if (notificationShown) {
                        notificationManager.cancel(NOTIFICATION_ID);
                    }
                }
                jobFinished(params, wantsReschedule);
            }
        }

        private boolean runBackupWithTokenRetry(String accessToken, String sourceGameDataDirName,
                                                String gameGoodName, String gameHeaderName,
                                                AtomicBoolean cancelled) {
            String token = accessToken;
            for (int attempt = 0; attempt < 2; attempt++) {
                DriveServiceHelper driveServiceHelper = new DriveServiceHelper(
                        DriveServiceHelper.getGoogleDriveService(token, getString(R.string.app_name_pro)));
                try {
                    return backupGameData(driveServiceHelper, sourceGameDataDirName, gameGoodName, gameHeaderName, cancelled);
                } catch (GoogleJsonResponseException e) {
                    if (e.getStatusCode() == 401 && attempt == 0 && !cancelled.get()) {
                        Log.w(TAG, "Google Drive returned 401; refreshing OAuth token and retrying");
                        token = GoogleDriveAuthHelper.refreshAccessTokenBlocking(getApplicationContext(), token);
                        if (token != null) {
                            continue;
                        }
                    }
                    Log.e(TAG, "Google Drive API error during backup of " + sourceGameDataDirName, e);
                    return false;
                } catch (IOException e) {
                    if (cancelled.get()) {
                        Log.i(TAG, "Google Drive backup cancelled for " + sourceGameDataDirName);
                    } else {
                        Log.e(TAG, "IO error during Google Drive backup of " + sourceGameDataDirName, e);
                    }
                    return false;
                }
            }
            return false;
        }
    }

    public void initChannels(Context context) {

        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
            return;
        }

        NotificationManager notificationManager =
                (NotificationManager) context.getSystemService(Context.NOTIFICATION_SERVICE);

        if (notificationManager != null) {
            NotificationChannel channel = new NotificationChannel(NOTIFICATION_CHANNEL_ID,
                    getString(R.string.exportGoogleDriveService_exportNotificationTitle), NotificationManager.IMPORTANCE_LOW);
            channel.enableVibration(false);
            channel.setSound(null,null);

            notificationManager.createNotificationChannel(channel);
        }
    }

    @Override
    public void onCreate() {
      // Start up the thread running the service.  Note that we create a
      // separate thread because the service normally runs in the process's
      // main thread, which we don't want to block.  We also make it
      // background priority so CPU-intensive work will not disrupt our UI.
      mHandlerThread = new HandlerThread("SyncToGoogleDriveWorker",
              Process.THREAD_PRIORITY_BACKGROUND);
      mHandlerThread.start();

      // Get the HandlerThread's Looper and use it for our Handler
      mServiceLooper = mHandlerThread.getLooper();
      mServiceHandler = new ServiceHandler(mServiceLooper);

      mAppData = new AppData(this);
      mGlobalPrefs = new GlobalPrefs( this, mAppData );
    }

    @Override
    public void onDestroy() {
        for (AtomicBoolean flag : mCancelledJobs.values()) {
            flag.set(true);
        }
        mCancelledJobs.clear();
        if (mHandlerThread != null) {
            mHandlerThread.quitSafely();
            mHandlerThread = null;
        }
        super.onDestroy();
    }

    /**
     * Schedulers syncing programs for a channel. The scheduler will listen to a {@link Uri} for a
     * particular channel.
     *
     * @param context for accessing the JobScheduler.
     * @param sourceGameDataDirName Foldet name to upload
     */
    public static void syncToGoogleDrive(Context context, String sourceGameDataDirName, String gameGoodName, String gameHeader, boolean nowRequired )
    {
        if (context == null || sourceGameDataDirName == null || gameGoodName == null || gameHeader == null) {
            return;
        }

        AppData appData = new AppData(context);
        GlobalPrefs globalPrefs = new GlobalPrefs( context, appData );

        ComponentName componentName = new ComponentName(context, SyncToGoogleDriveService.class);

        int hash = sourceGameDataDirName.hashCode();
        JobInfo.Builder builder = new JobInfo.Builder(JOB_ID + hash, componentName);

        builder.setMinimumLatency(1);
        builder.setPersisted(true);

        if (globalPrefs.backupOverCellData || nowRequired) {
            builder.setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY);
        } else {
            builder.setRequiredNetworkType(JobInfo.NETWORK_TYPE_UNMETERED);
        }

        PersistableBundle bundle = new PersistableBundle();
        bundle.putString(ActivityHelper.Keys.FILE_PATH, sourceGameDataDirName);
        bundle.putString(ActivityHelper.Keys.ROM_GOOD_NAME, gameGoodName);
        bundle.putString(ActivityHelper.Keys.ROM_HEADER_NAME, gameHeader);
        builder.setExtras(bundle);

        JobScheduler scheduler = (JobScheduler) context.getSystemService(Context.JOB_SCHEDULER_SERVICE);
        if (scheduler != null) {
            scheduler.cancel(JOB_ID + hash);
            scheduler.schedule(builder.build());
        }
    }

    @Override
    public boolean onStartJob(JobParameters params) {

        if(params != null)
        {
            PersistableBundle extras = params.getExtras();
            String sourceGameDataDirName = extras.getString(ActivityHelper.Keys.FILE_PATH);
            String gameGoodName = extras.getString(ActivityHelper.Keys.ROM_GOOD_NAME);
            String gameHeaderName = extras.getString(ActivityHelper.Keys.ROM_HEADER_NAME);

            if (sourceGameDataDirName != null && gameGoodName != null && gameHeaderName != null) {
                Log.d(TAG, "New path added: " + sourceGameDataDirName + " good name=" + gameGoodName +
                        " game header=" + gameHeaderName);

                mCancelledJobs.put(params.getJobId(), new AtomicBoolean(false));
                mActiveJobs.incrementAndGet();

                Message msgHandler = mServiceHandler.obtainMessage();
                msgHandler.obj = params;
                mServiceHandler.sendMessage(msgHandler);
                return true;
            }
        }
        return false;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        if (params != null) {
            AtomicBoolean cancelled = mCancelledJobs.get(params.getJobId());
            if (cancelled != null) {
                cancelled.set(true);
            }
        }
        return true;
    }

    @Override
    public void onNetworkChanged(@NonNull JobParameters params) {
        Log.d(TAG, "Network changed for job " + params.getJobId());
    }
}

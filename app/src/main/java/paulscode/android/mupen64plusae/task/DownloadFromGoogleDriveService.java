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

import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Binder;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Process;
import android.text.TextUtils;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.core.app.NotificationCompat;
import androidx.documentfile.provider.DocumentFile;

import com.google.api.client.googleapis.json.GoogleJsonResponseException;

import paulscode.android.mupen64plusae.R;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import paulscode.android.mupen64plusae.ActivityHelper;
import paulscode.android.mupen64plusae.dialog.ProgressDialog;
import paulscode.android.mupen64plusae.persistent.AppData;
import paulscode.android.mupen64plusae.persistent.ConfigFile;
import paulscode.android.mupen64plusae.persistent.DataPrefsActivity;
import paulscode.android.mupen64plusae.persistent.GamePrefs;
import paulscode.android.mupen64plusae.persistent.GlobalPrefs;
import paulscode.android.mupen64plusae.util.CountryCode;
import paulscode.android.mupen64plusae.util.DriveServiceHelper;
import paulscode.android.mupen64plusae.util.FileUtil;
import paulscode.android.mupen64plusae.util.GoogleDriveAuthHelper;
import paulscode.android.mupen64plusae.util.GoogleDriveFileHolder;
import paulscode.android.mupen64plusae.util.Notifier;

@SuppressWarnings("FieldCanBeLocal")
public class DownloadFromGoogleDriveService extends Service
{
    private int mStartId;
    private HandlerThread mHandlerThread;
    private Looper mServiceLooper;
    private ServiceHandler mServiceHandler;

    private final IBinder mBinder = new LocalBinder();
    private DownloadFilesListener mListener = null;
    private boolean mbStopped = false;

    private AppData mAppData = null;
    private GlobalPrefs mGlobalPrefs = null;

    String mRomMd5;
    String mRomCrc;
    String mRomHeaderName;
    String mRomGoodName;
    byte mRomCountryCode;
    ConfigFile mConfig;

    String mCurrentDialogText = "";

    boolean mServiceInProgress = false;

    static class GameDownloadItem {
        final String gameDir1;
        final String gameDir2;
        final String romGoodName;
        final String romHeader;

        GameDownloadItem(String gameDir1, String gameDir2, String romGoodName, String romHeader) {
            this.gameDir1 = gameDir1;
            this.gameDir2 = gameDir2;
            this.romGoodName = romGoodName;
            this.romHeader = romHeader;
        }

        boolean isSimilar(String fileName) {
            return gameDir1.equals(fileName) ||
                    gameDir2.equals(fileName) ||
                    fileName.startsWith(romGoodName) ||
                    fileName.startsWith(romHeader);
        }
    }

    boolean containsSimlar(List<GameDownloadItem> items, String fileName) {
        for (GameDownloadItem item : items) {
            if (item.isSimilar(fileName)) {
                return true;
            }
        }

        return false;
    }

    final static int ONGOING_NOTIFICATION_ID = 1;
    final static String NOTIFICATION_CHANNEL_ID = "CopyFilesServiceChannel";
    
    public interface DownloadFilesListener
    {
        //This is called once the task is complete
        void onDownloadFinished();
        
        //This is called when the service is destroyed
        void onServiceDestroyed();
        
        //This is called to get a progress dialog object
        ProgressDialog GetProgressDialog();
    }

    /**
     * Class used for the client Binder.  Because we know this service always
     * runs in the same process as its clients, we don't need to deal with IPC.
     */
    public class LocalBinder extends Binder {
        public DownloadFromGoogleDriveService getService() {
            // Return this instance of this class so clients can call public methods
            return DownloadFromGoogleDriveService.this;
        }
    }

    private DocumentFile getExternalParentGameFolder()
    {
        if (TextUtils.isEmpty(mGlobalPrefs.externalFileStoragePath)) {
            return null;
        }
        return FileUtil.getDocumentFileTree(getApplicationContext(), Uri.parse(mGlobalPrefs.externalFileStoragePath));
    }

    private DocumentFile getInternalParentGameFolder()
    {
        File gameDataFolder = new File(mAppData.gameDataDir).getParentFile();
        return FileUtil.getDocumentFileTree(getApplicationContext(), Uri.fromFile(gameDataFolder));
    }

    private void showToastOnMainThread(final String message)
    {
        new Handler(Looper.getMainLooper()).post(() ->
                Notifier.showToast(getApplicationContext(), message));
    }

    // Handler that receives messages from the thread
    private final class ServiceHandler extends Handler {
        ServiceHandler(Looper looper) {
            super(looper);
        }
        
        @Override
        public void handleMessage(@NonNull Message msg)
        {
            if (mServiceInProgress) {
                return;
            }

            mServiceInProgress = true;

            String accessToken = GoogleDriveAuthHelper.getAccessTokenBlocking(getApplicationContext());

            boolean singleGame = mRomMd5 != null && mRomCrc != null && mRomHeaderName != null &&
                    mRomGoodName != null;
            boolean allData = mRomMd5 == null && mRomCrc == null && mRomHeaderName == null &&
                    mRomGoodName == null;

            List<GameDownloadItem> downloadItems = new ArrayList<>();

            if (allData) {

                for ( final String md5 : mConfig.keySet() ) {
                    if (!ConfigFile.SECTIONLESS_NAME.equals(md5)) {

                        String crc = mConfig.get( md5, "crc" );
                        String headerName = mConfig.get( md5, "headerName" );
                        String goodName = mConfig.get(md5, "goodName");
                        String countryCode = mConfig.get(md5, "countryCode");

                        if (crc != null && headerName != null && goodName != null && countryCode != null) {
                            CountryCode countryCodeEnum = CountryCode.getCountryCode(Byte.parseByte(countryCode));

                            GamePrefs gamePrefs = new GamePrefs(getApplicationContext(), md5, crc, headerName, goodName,
                                    countryCodeEnum.toString(), mAppData, mGlobalPrefs);
                            String gameDataDirName1 = gamePrefs.getGameDataDirName();
                            gamePrefs.useAlternateGameDataDir();
                            String gameDataDirName2 = gamePrefs.getGameDataDirName();

                            GameDownloadItem downloadItem = new GameDownloadItem(gameDataDirName1, gameDataDirName2, goodName, headerName);
                            downloadItems.add(downloadItem);
                        }
                    }
                }
            } else {
                GamePrefs gamePrefs = new GamePrefs(getApplicationContext(), mRomMd5, mRomCrc, mRomHeaderName, mRomGoodName,
                        CountryCode.getCountryCode(mRomCountryCode).toString(), mAppData, mGlobalPrefs);
                String gameDataDirName1 = gamePrefs.getGameDataDirName();
                gamePrefs.useAlternateGameDataDir();
                String gameDataDirName2 = gamePrefs.getGameDataDirName();

                GameDownloadItem downloadItem = new GameDownloadItem(gameDataDirName1, gameDataDirName2, mRomGoodName, mRomHeaderName);
                downloadItems.add(downloadItem);
            }

            if (accessToken == null) {
                Log.e("DownloadFromGDrive", "Unable to download: Google Drive access token is null");
                showToastOnMainThread("Not signed in to Google Drive");
            } else if (singleGame || allData) {
                DocumentFile destData;
                if (mGlobalPrefs.useExternalStorge) {
                    destData = getExternalParentGameFolder();
                } else {
                    destData = getInternalParentGameFolder();
                }

                if (destData == null) {
                    Log.e("DownloadFromGDrive", "Unable to resolve destination game data parent folder");
                    showToastOnMainThread("Unable to access game data folder");
                } else {
                    String token = accessToken;
                    for (int attempt = 0; attempt < 2; attempt++) {
                        DriveServiceHelper driveServiceHelper = new DriveServiceHelper(
                                DriveServiceHelper.getGoogleDriveService(token, getString(R.string.app_name_pro)));
                        try {
                            File gameDataFolder = new File(mAppData.gameDataDir);
                            DocumentFile gameDataDir = FileUtil.createFolderIfNotPresent(getApplicationContext(), destData, gameDataFolder.getName());

                            if (gameDataDir == null || TextUtils.isEmpty(gameDataDir.getName())) {
                                Log.e("DownloadFromGDrive", "Unable to access or create local GameData folder");
                                showToastOnMainThread("Unable to access game data folder");
                                break;
                            }

                            GoogleDriveFileHolder gameFolder = driveServiceHelper.getExistingFolder(getString(R.string.app_name_pro), null);

                            if (gameFolder == null) {
                                Log.w("DownloadFromGDrive", "No Google Drive backup folder found");
                                showToastOnMainThread("No Google Drive backup found");
                                break;
                            }

                            List<GoogleDriveFileHolder> files = driveServiceHelper.queryFiles(gameFolder.getId());

                            for (GoogleDriveFileHolder file : files) {
                                int maxStringLength = 30;
                                int endIndex = Math.min(file.getName().length(), maxStringLength);

                                if (containsSimlar(downloadItems, file.getName())) {
                                    mCurrentDialogText = file.getName().substring(0, endIndex);
                                    if (mListener != null && mListener.GetProgressDialog() != null) {
                                        mListener.GetProgressDialog().setText(mCurrentDialogText);
                                    }

                                    // First delete the old before downloading
                                    DocumentFile gameDataFile = gameDataDir.findFile(file.getName());

                                    if (gameDataFile != null) {
                                        FileUtil.deleteFolder(gameDataFile);
                                    }

                                    // Then actually download
                                    if (!driveServiceHelper.downloadFolder(getApplicationContext(), gameDataDir, file))
                                    {
                                        Log.d("DownloadFromGDrive", "Unable to download folder");
                                    }
                                }

                                if (mbStopped) break;
                            }
                            break;
                        } catch (GoogleJsonResponseException e) {
                            if (e.getStatusCode() == 401 && attempt == 0 && !mbStopped) {
                                Log.w("DownloadFromGDrive", "Google Drive returned 401; refreshing OAuth token and retrying");
                                token = GoogleDriveAuthHelper.refreshAccessTokenBlocking(getApplicationContext(), token);
                                if (token != null) {
                                    continue;
                                }
                            }
                            Log.e("DownloadFromGDrive", "Google Drive API error during download", e);
                            showToastOnMainThread("Google Drive download failed");
                            break;
                        } catch (IOException e) {
                            Log.e("DownloadFromGDrive", "IO error during Google Drive download", e);
                            showToastOnMainThread("Google Drive download failed");
                            break;
                        }
                    }
                }
            }
            
            if (mListener != null)
            {
                mListener.onDownloadFinished();
            }

            // Stop the service using the startId, so that we don't stop
            // the service in the middle of handling another job
            stopSelf(msg.arg1);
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
                    getString(R.string.importGoogleDriveService_importNotificationTitle), NotificationManager.IMPORTANCE_LOW);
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
        mHandlerThread = new HandlerThread("DownloadFromGoogleDriveWorker",
                Process.THREAD_PRIORITY_BACKGROUND);
        mHandlerThread.start();

        // Get the HandlerThread's Looper and use it for our Handler
        mServiceLooper = mHandlerThread.getLooper();
        mServiceHandler = new ServiceHandler(mServiceLooper);

        //Show the notification
        initChannels(getApplicationContext());
        Intent notificationIntent = new Intent(this, DataPrefsActivity.class);
        notificationIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent pendingIntent = PendingIntent.getActivity(this, 0, notificationIntent, PendingIntent.FLAG_IMMUTABLE);
        NotificationCompat.Builder builder =
                new NotificationCompat.Builder(this, NOTIFICATION_CHANNEL_ID).setSmallIcon(R.drawable.icon)
                        .setContentTitle(getString(R.string.importGoogleDriveService_importNotificationTitle))
                        .setContentText(getString(R.string.toast_pleaseWait))
                        .setContentIntent(pendingIntent);
        startForeground(ONGOING_NOTIFICATION_ID, builder.build());

        mAppData = new AppData(this);
        mGlobalPrefs = new GlobalPrefs( this, mAppData );
        mConfig = new ConfigFile(mGlobalPrefs.romInfoCacheCfg);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        mStartId = startId;

        if(intent != null) {
            Bundle extras = intent.getExtras();

            if (extras == null) {
                throw new IllegalArgumentException("Invalid parameters passed to CoreService");
            }

            mRomMd5 = extras.getString( ActivityHelper.Keys.ROM_MD5 );
            mRomCrc = extras.getString( ActivityHelper.Keys.ROM_CRC );
            mRomHeaderName = extras.getString( ActivityHelper.Keys.ROM_HEADER_NAME );
            mRomGoodName = extras.getString( ActivityHelper.Keys.ROM_GOOD_NAME );
            mRomCountryCode = extras.getByte( ActivityHelper.Keys.ROM_COUNTRY_CODE );

        }

        // If we get killed, after returning from here, restart
        return START_STICKY;
    }
    
    @Override
    public void onDestroy()
    {
        mbStopped = true;
        if (mHandlerThread != null) {
            mHandlerThread.quitSafely();
            mHandlerThread = null;
        }
        if (mListener != null)
        {
            mListener.onServiceDestroyed();
        }
        super.onDestroy();
    }

    void stop() {
        mbStopped = true;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return mBinder;
    }
    
    public void setDownloadFilesListener(DownloadFilesListener downloadFilesListener)
    {
        mListener = downloadFilesListener;
        mListener.GetProgressDialog().setOnCancelListener(this::stop);
        mListener.GetProgressDialog().setText(mCurrentDialogText);
        
        // For each start request, send a message to start a job and deliver the
        // start ID so we know which request we're stopping when we finish the job
        Message msg = mServiceHandler.obtainMessage();
        msg.arg1 = mStartId;
        mbStopped = false;

        mServiceHandler.sendMessage(msg);
    }
}

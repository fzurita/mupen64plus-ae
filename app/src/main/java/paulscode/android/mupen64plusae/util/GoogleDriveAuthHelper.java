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
 */
package paulscode.android.mupen64plusae.util;

import android.accounts.Account;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.android.gms.auth.api.identity.AuthorizationClient;
import com.google.android.gms.auth.api.identity.AuthorizationRequest;
import com.google.android.gms.auth.api.identity.AuthorizationResult;
import com.google.android.gms.auth.api.identity.ClearTokenRequest;
import com.google.android.gms.auth.api.identity.Identity;
import com.google.android.gms.auth.api.identity.RevokeAccessRequest;
import com.google.android.gms.common.Scopes;
import com.google.android.gms.common.api.Scope;
import com.google.android.gms.tasks.Tasks;
import com.google.api.services.drive.Drive;
import com.google.api.services.drive.DriveScopes;
import com.google.api.services.drive.model.About;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import paulscode.android.mupen64plusae.R;

/**
 * Helper for managing Google Drive OAuth 2.0 authorization via Google Play Services
 * {@link AuthorizationClient}.
 */
public final class GoogleDriveAuthHelper {
    private static final String TAG = "GoogleDriveAuthHelper";
    private static final String PREFS_NAME = "google_drive_auth";
    private static final String KEY_SIGNED_OUT = "signed_out";
    private static final String KEY_ACCOUNT_EMAIL = "account_email";
    private static final String GOOGLE_ACCOUNT_TYPE = "com.google";

    private static final List<Scope> DRIVE_SCOPES = Arrays.asList(
            new Scope(DriveScopes.DRIVE_FILE),
            new Scope(Scopes.EMAIL));

    private static final ExecutorService IO_EXECUTOR = Executors.newSingleThreadExecutor();

    public interface AuthCheckCallback {
        void onResult(boolean authorized);
    }

    private GoogleDriveAuthHelper() {
    }

    private static SharedPreferences getPrefs(@NonNull Context context) {
        return context.getApplicationContext().getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
    }

    public static boolean isSignedOut(@NonNull Context context) {
        return getPrefs(context).getBoolean(KEY_SIGNED_OUT, false);
    }

    @Nullable
    public static String getSavedAccountEmail(@NonNull Context context) {
        return getPrefs(context).getString(KEY_ACCOUNT_EMAIL, null);
    }

    public static void saveAccountEmail(@NonNull Context context, @Nullable String email) {
        SharedPreferences.Editor editor = getPrefs(context).edit();
        if (TextUtils.isEmpty(email)) {
            editor.remove(KEY_ACCOUNT_EMAIL);
        } else {
            editor.putString(KEY_ACCOUNT_EMAIL, email);
        }
        editor.apply();
    }

    /**
     * Builds an {@link AuthorizationRequest} for Google Drive access.
     *
     * @param context               Application or activity context.
     * @param forceAccountSelection True to prompt the user to select an account (e.g. after sign-out).
     */
    @NonNull
    public static AuthorizationRequest buildAuthorizationRequest(
            @NonNull Context context, boolean forceAccountSelection) {
        AuthorizationRequest.Builder builder = AuthorizationRequest.builder()
                .setRequestedScopes(DRIVE_SCOPES);

        if (forceAccountSelection) {
            builder.setPrompt(AuthorizationRequest.Prompt.SELECT_ACCOUNT);
        } else {
            String savedEmail = getSavedAccountEmail(context);
            if (!TextUtils.isEmpty(savedEmail)) {
                builder.setAccount(new Account(savedEmail, GOOGLE_ACCOUNT_TYPE));
            }
        }

        return builder.build();
    }

    /**
     * Records a successful sign-in and resolves the authorized Google account email in the
     * background so future requests and sign-out revocation target the exact account.
     */
    public static void onSignedIn(@NonNull Context context, @NonNull String accessToken) {
        Context appContext = context.getApplicationContext();
        getPrefs(appContext).edit().putBoolean(KEY_SIGNED_OUT, false).apply();

        IO_EXECUTOR.execute(() -> {
            String email = fetchAccountEmailBlocking(appContext, accessToken);
            if (!TextUtils.isEmpty(email)) {
                saveAccountEmail(appContext, email);
            }
        });
    }

    /**
     * Asynchronously checks whether Google Drive authorization is currently granted without
     * prompting the user.
     */
    public static void checkAuthorized(@NonNull Context context, @NonNull AuthCheckCallback callback) {
        if (isSignedOut(context)) {
            callback.onResult(false);
            return;
        }

        Identity.getAuthorizationClient(context)
                .authorize(buildAuthorizationRequest(context, false))
                .addOnSuccessListener(result -> {
                    boolean authorized = result != null
                            && !result.hasResolution()
                            && !TextUtils.isEmpty(result.getAccessToken());
                    callback.onResult(authorized);
                })
                .addOnFailureListener(e -> {
                    Log.w(TAG, "Unable to verify Google Drive authorization", e);
                    callback.onResult(false);
                });
    }

    /**
     * Synchronously retrieves a fresh Google Drive OAuth access token for background services.
     * Must NOT be called on the main thread.
     *
     * @return Access token if authorized, or {@code null} if signed out or user consent is required.
     */
    @Nullable
    public static String getAccessTokenBlocking(@NonNull Context context) {
        Context appContext = context.getApplicationContext();
        if (isSignedOut(appContext)) {
            return null;
        }

        try {
            AuthorizationResult result = Tasks.await(
                    Identity.getAuthorizationClient(appContext)
                            .authorize(buildAuthorizationRequest(appContext, false)));
            if (result == null) {
                Log.w(TAG, "Google Drive authorization returned null result");
                return null;
            }
            if (result.hasResolution()) {
                Log.w(TAG, "Google Drive authorization requires user interaction (savedEmail="
                        + (!TextUtils.isEmpty(getSavedAccountEmail(appContext))) + ")");
                return null;
            }
            if (TextUtils.isEmpty(result.getAccessToken())) {
                Log.w(TAG, "Google Drive authorization returned empty access token");
                return null;
            }

            String token = result.getAccessToken();
            if (TextUtils.isEmpty(getSavedAccountEmail(appContext))) {
                String email = fetchAccountEmailBlocking(appContext, token);
                if (!TextUtils.isEmpty(email)) {
                    saveAccountEmail(appContext, email);
                }
            }
            return token;
        } catch (ExecutionException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            Log.w(TAG, "Failed to obtain Google Drive access token", e);
            return null;
        }
    }

    /**
     * Clears a cached/expired OAuth access token and fetches a fresh one synchronously.
     * Must NOT be called on the main thread.
     */
    @Nullable
    public static String refreshAccessTokenBlocking(@NonNull Context context, @Nullable String expiredToken) {
        Context appContext = context.getApplicationContext();
        if (!TextUtils.isEmpty(expiredToken)) {
            try {
                ClearTokenRequest clearRequest = ClearTokenRequest.builder()
                        .setToken(expiredToken)
                        .build();
                Tasks.await(Identity.getAuthorizationClient(appContext).clearToken(clearRequest));
            } catch (ExecutionException | InterruptedException e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                Log.w(TAG, "Could not clear expired Google Drive access token", e);
            }
        }
        return getAccessTokenBlocking(appContext);
    }

    /**
     * Signs out of Google Drive by marking the local state signed out, clearing any cached token,
     * and revoking granted Drive scopes for the authorized Google account.
     */
    public static void signOut(@NonNull Context context, @NonNull Runnable onCompleteMainThread) {
        Context appContext = context.getApplicationContext();
        String previouslySavedEmail = getSavedAccountEmail(appContext);

        // Immediately mark signed out locally so background sync/download stop even if offline.
        getPrefs(appContext).edit()
                .putBoolean(KEY_SIGNED_OUT, true)
                .remove(KEY_ACCOUNT_EMAIL)
                .apply();

        IO_EXECUTOR.execute(() -> {
            AuthorizationClient client = Identity.getAuthorizationClient(appContext);
            String emailToRevoke = previouslySavedEmail;
            String tokenToClear = null;

            try {
                AuthorizationRequest.Builder reqBuilder = AuthorizationRequest.builder()
                        .setRequestedScopes(DRIVE_SCOPES);
                if (!TextUtils.isEmpty(emailToRevoke)) {
                    reqBuilder.setAccount(new Account(emailToRevoke, GOOGLE_ACCOUNT_TYPE));
                }

                AuthorizationResult result = Tasks.await(client.authorize(reqBuilder.build()));
                if (result != null && !result.hasResolution() && !TextUtils.isEmpty(result.getAccessToken())) {
                    tokenToClear = result.getAccessToken();
                    if (TextUtils.isEmpty(emailToRevoke)) {
                        emailToRevoke = fetchAccountEmailBlocking(appContext, tokenToClear);
                    }
                }
            } catch (ExecutionException | InterruptedException e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                Log.w(TAG, "Could not inspect current Drive authorization during sign-out", e);
            }

            if (!TextUtils.isEmpty(tokenToClear)) {
                try {
                    ClearTokenRequest clearRequest = ClearTokenRequest.builder()
                            .setToken(tokenToClear)
                            .build();
                    Tasks.await(client.clearToken(clearRequest));
                } catch (ExecutionException | InterruptedException e) {
                    if (e instanceof InterruptedException) {
                        Thread.currentThread().interrupt();
                    }
                    Log.w(TAG, "Could not clear cached Drive token during sign-out", e);
                }
            }

            if (!TextUtils.isEmpty(emailToRevoke)) {
                try {
                    RevokeAccessRequest revokeRequest = RevokeAccessRequest.builder()
                            .setAccount(new Account(emailToRevoke, GOOGLE_ACCOUNT_TYPE))
                            .setScopes(DRIVE_SCOPES)
                            .build();
                    Tasks.await(client.revokeAccess(revokeRequest));
                } catch (ExecutionException | InterruptedException e) {
                    if (e instanceof InterruptedException) {
                        Thread.currentThread().interrupt();
                    }
                    Log.w(TAG, "Could not revoke Google Drive access during sign-out", e);
                }
            }

            new Handler(Looper.getMainLooper()).post(onCompleteMainThread);
        });
    }

    @Nullable
    private static String fetchAccountEmailBlocking(@NonNull Context context, @NonNull String accessToken) {
        try {
            Drive drive = DriveServiceHelper.getGoogleDriveService(
                    accessToken, context.getString(R.string.app_name_pro));
            About about = drive.about().get().setFields("user(emailAddress)").execute();
            if (about != null && about.getUser() != null) {
                return about.getUser().getEmailAddress();
            }
        } catch (IOException e) {
            Log.w(TAG, "Unable to query Google Drive account email", e);
        }
        return null;
    }
}

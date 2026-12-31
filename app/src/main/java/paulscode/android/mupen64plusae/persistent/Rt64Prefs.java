package paulscode.android.mupen64plusae.persistent;

import android.content.Context;
import android.hardware.display.DisplayManager;
import android.os.Build;
import android.provider.Settings;
import android.view.Display;
import android.view.WindowManager;

import paulscode.android.mupen64plusae.profile.Profile;

import static paulscode.android.mupen64plusae.persistent.GamePrefs.getSafeInt;

public class Rt64Prefs {

    public final boolean fullscreen;
    public final int resolutionMode;
    public final int resolutionScale;
    public final int aspectRatio;
    public final int antialiasing;
    public final int filtering;
    public final int displayBuffering;
    public final int internalColorFormat;
    public final boolean threePointFiltering;
    public final int upscale2D;
    public final boolean removeBlackBorders;
    public final int refreshRate;
    public final int refreshRateTarget;
    public final int displayRefreshRate;
    public final int presentFit;
    public final boolean deinterlace;

    Rt64Prefs(Context context, final Profile emulationProfile) {
        fullscreen = true;
        resolutionMode = getSafeInt(emulationProfile, "rt64ResolutionMode", 1);
        resolutionScale = getSafeInt(emulationProfile, "rt64ResolutionScale", 2);
        aspectRatio = getSafeInt(emulationProfile, "rt64AspectRatio", 0);
        antialiasing = getSafeInt(emulationProfile, "rt64Antialiasing", 0);
        filtering = getSafeInt(emulationProfile, "rt64Filtering", 1);
        displayBuffering = getSafeInt(emulationProfile, "rt64DisplayBuffering", 1);
        internalColorFormat = getSafeInt(emulationProfile, "rt64InternalColorFormat", 0);
        threePointFiltering = emulationProfile.get("rt64ThreePointFiltering", "True").equals("True");
        upscale2D = getSafeInt(emulationProfile, "rt64Upscale2D", 1);
        removeBlackBorders = emulationProfile.get("rt64RemoveBlackBorders", "False").equals("True");
        refreshRate = getSafeInt(emulationProfile, "rt64RefreshRate", 1);
        refreshRateTarget = getSafeInt(emulationProfile, "rt64RefreshRateTarget", 60);
        displayRefreshRate = detectDisplayRefreshRate(context);
        presentFit = getSafeInt(emulationProfile, "rt64PresentFit", 0);
        deinterlace = emulationProfile.get("rt64Deinterlace", "True").equals("True");
    }

    private static int detectDisplayRefreshRate(Context context) {
        if (context == null) {
            return 60;
        }

        Display display = null;
        DisplayManager displayManager = (DisplayManager) context.getSystemService(Context.DISPLAY_SERVICE);
        if (displayManager != null) {
            display = displayManager.getDisplay(Display.DEFAULT_DISPLAY);
        }
        if (display == null) {
            WindowManager windowManager = (WindowManager) context.getSystemService(Context.WINDOW_SERVICE);
            if (windowManager != null) {
                //noinspection deprecation
                display = windowManager.getDefaultDisplay();
            }
        }
        if (display == null) {
            return 60;
        }

        float rate = display.getRefreshRate();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            Display.Mode currentMode = display.getMode();
            if (currentMode != null) {
                final int curWidth = currentMode.getPhysicalWidth();
                final int curHeight = currentMode.getPhysicalHeight();
                for (Display.Mode mode : display.getSupportedModes()) {
                    if (mode.getPhysicalWidth() == curWidth && mode.getPhysicalHeight() == curHeight) {
                        rate = Math.max(rate, mode.getRefreshRate());
                    }
                }
            }
        }

        // Respect the user's Smooth Display / peak refresh rate setting when configured.
        try {
            float peakRefreshRate = Settings.System.getFloat(context.getContentResolver(), "peak_refresh_rate", 0.0f);
            if (peakRefreshRate > 1.0f && peakRefreshRate < 1000.0f) {
                rate = Math.min(rate, peakRefreshRate);
            }
        } catch (Exception ignored) {
            // Fall back to the detected display mode refresh rate.
        }

        int rounded = Math.round(rate);
        if (rounded < 30 || rounded > 240) {
            return 60;
        }
        return rounded;
    }
}

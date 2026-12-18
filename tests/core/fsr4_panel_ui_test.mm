// SPDX-License-Identifier: MIT
// Native AppKit interaction/layout check; no game, hook or Windows DLL.
#define main fsr4_panel_app_main
#include "../../tools/crossover/panel_app.mm"
#undef main
#include <stdexcept>

static void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

static void choose_stop(PanelApp *panel, int profile) {
    panel.modeSlider.doubleValue = stop_for_profile(profile);
    [panel changed:panel.modeSlider];
}

static void check_layout(NSView *content) {
    NSArray<NSView *> *views = content.subviews;
    for (NSUInteger i = 0; i < views.count; ++i) {
        if (views[i].hidden) continue;
        require(NSContainsRect(content.bounds, views[i].frame), "control outside the panel");
        for (NSUInteger j = 0; j < i; ++j) {
            if (views[j].hidden) continue;
            require(!NSIntersectsRect(views[i].frame, views[j].frame), "panel controls overlap");
        }
    }
}

int main() { @autoreleasepool { try {
    char temporary[] = "/tmp/fsr4-panel-ui-XXXXXX";
    require(mkdtemp(temporary), "cannot create temporary root"); g_root=temporary;
    NSError *error=nil;
    require([NSFileManager.defaultManager createDirectoryAtPath:[NSString stringWithUTF8String:dist_path("").c_str()]
        withIntermediateDirectories:YES attributes:nil error:&error], "cannot create fixture directory");
    [NSApplication sharedApplication];
    for (const char *key : {"FSR4_PROFILE", "FSR4_LOSSY2_WEIGHTS", "FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV",
                            "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP",
                            "FSR4_LOSSY_FAST_HISTORY", "FSR4_LOSSY_SKIP_RULES", "FSR4_NEW_LOOK",
                            "FSR4_VSYNC", "FSR4_FPS_LIMIT", "FSR4_ANISO", "FSR4_DISPLAY_SETTINGS"}) unsetenv(key);
    PanelApp *panel=[PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    // Without optional weights, the stable default offers just Exact and Lite.
    require(panel.modeSlider.numberOfTickMarks==2 && panel.modeSlider.allowsTickMarkValuesOnly && !panel.modeSlider.continuous,
            "mode slider is not discrete or applies while dragging");
    require(panel.modeSlider.minValue==0 && panel.modeSlider.maxValue==1, "mode slider bounds wrong");
    require([panel.modeExplanation.stringValue isEqual:kModeExplanation], "mode explanation hidden/changed");
    require(!NSIntersectsRect(panel.modeExplanation.frame,panel.slider.frame), "explanation overlaps sharpness");
    require(!NSIntersectsRect(panel.captureButton.frame,panel.captureMessage.frame), "capture controls overlap");
    require(panel.panel.contentView.bounds.size.height>=578, "new panel content is clipped");
    check_layout(panel.panel.contentView);
    require(read_new_look() && !lossy_grid_enabled(), "missing keys did not select stable Lossy defaults");
    require([panel.lossyGrid.title isEqual:@"Fast Beta mode"] && panel.lossyGrid.hidden && !panel.lossyGrid.enabled
            && panel.lossyGrid.state==NSControlStateValueOff, "Beta visible/available on ordinary Lite");
    require([panel.newLook.title isEqual:@"Preserve fine details"] && panel.newLook.hidden && !panel.newLook.enabled
            && panel.newLook.state==NSControlStateValueOff, "fine-details button/default wrong");
    require(panel.fastHistory.hidden && panel.gridPreset.hidden && panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta controls visible on ordinary Lite");
    choose_stop(panel, 2);
    float sharp,strength; bool rcas,fix; int profile;
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2, "Quality endpoint did not select Exact");
    check_layout(panel.panel.contentView);
    panel.pixelFix.state=NSControlStateValueOn; choose_stop(panel, 5);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==6 && fix, "Lite stop lost the remembered fix");
    check_layout(panel.panel.contentView);
    choose_stop(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && fix && panel.pixelFix.hidden, "Exact switch lost/used Lite fix");
    g_has_lite_lossy = true;
    [panel refresh];
    choose_stop(panel, 7);
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile == 7 && !panel.newLook.hidden && panel.newLook.enabled && panel.newLook.state == NSControlStateValueOn,
            "stable Lite Lossy did not enable fine details");
    require(!panel.lossyGrid.hidden && panel.lossyGrid.enabled && panel.lossyGrid.state == NSControlStateValueOff, "Beta not opt-in");
    require(panel.fastHistory.hidden && panel.gridPreset.hidden && panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta controls visible while Beta is off");
    check_layout(panel.panel.contentView);
    require(!read_kv(dist_path("panel.conf")).count("lossy_grid"), "panel save wrote implicit lossy_grid key");
    [panel.lossyGrid performClick:nil];
    require(read_kv(dist_path("panel.conf"))["lossy_grid"] == "1" && panel.newLook.hidden && !panel.newLook.enabled
            && panel.newLook.state == NSControlStateValueOff && read_new_look(), "Beta discarded or showed fine details");
    require(!panel.fastHistory.hidden && !panel.gridPreset.hidden && panel.gridPreset.selectedSegment == 1
            && !panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta on with skip off did not show Auto grid or hide skip quality");
    require([panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta)"], "Fast Beta label missing");
    require([panel.lossyGrid.toolTip containsString:@"Beta 3"], "Beta tooltip missing explanation");
    check_layout(panel.panel.contentView);
    panel.gridPreset.selectedSegment = 3; // Max (/5)
    [panel changed:panel.gridPreset];
    require(fabsf(read_lossy_grid().gridDiv - 5.0f) < 0.01f
            && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta, /5)"],
            "Beta 3 /5 grid preset click failed");
    panel.gridPreset.selectedSegment = 1; // Back to Auto
    [panel changed:panel.gridPreset];
    require(read_lossy_grid().gridDiv == 0.0f
            && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta)"],
            "Beta 3 Auto grid restore failed");
    require(panel.modeSlider.numberOfTickMarks == 4 && stop_for_profile(4) >= 0, "Beta did not unlock Full Lossy");
    choose_stop(panel, 4);
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==4 && panel.newLook.hidden && !panel.newLook.enabled && !panel.lossyGrid.hidden && panel.lossyGrid.enabled,
            "Full Lossy Beta toggle unavailable");
    check_layout(panel.panel.contentView);
    [panel.lossyGrid performClick:nil];
    require(read_kv(dist_path("panel.conf"))["lossy_grid"] == "0" && panel.modeSlider.numberOfTickMarks == 3,
            "turning off Beta did not restore stable stops");
    require(write_settings(.235f,false,8,false,.7f), "cannot save retired fixture"); [panel refresh];
    panel.slider.doubleValue=.3; [panel changed:panel.slider];
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==8 && fabs(sharp-.3)<.001 && !rcas && fabs(strength-.7)<.001, "unrelated edit replaced retired mode/settings");
    choose_stop(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && !rcas, "explicit recovery from tiled failed");
    // An explicit new-look opt-out survives unrelated edits and profile switches.
    require(write_settings(.3f,false,7,false,.7f,0,0), "cannot save legacy new-look fixture"); [panel refresh];
    require(!panel.newLook.hidden && panel.newLook.enabled && panel.newLook.state==NSControlStateValueOff, "fine details not available for Lite Lossy");
    [panel.newLook performClick:nil];
    require(read_new_look() && [panel.modeValue.stringValue containsString:@"fine details"], "fine details click did not apply");
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==7 && !rcas && fabs(strength-.7)<.001, "fine details click changed model/RCAS/fix strength");
    choose_stop(panel, 2);
    require(panel.newLook.hidden && !panel.newLook.enabled && read_new_look(), "Exact used/discarded fine details preference");
    panel.slider.doubleValue=.4; [panel changed:panel.slider];
    require(read_new_look(), "sharpness discarded fine details preference");
    choose_stop(panel, 7);
    require(!panel.newLook.hidden && panel.newLook.enabled && read_new_look(), "Lite Lossy did not restore fine details preference");
    [panel.newLook performClick:nil];
    require(!read_new_look() && ![panel.modeValue.stringValue containsString:@"fine details"], "fine details opt-out did not restore base label");
    // Manual custom divisor/skip in panel.conf survive unrelated panel edits.
    require(write_settings(.4f, false, 7, false, .7f, 1, 1, 2.875f, 1.35f, 4, 0, 2), "cannot save manual grid overrides");
    [panel refresh];
    require(panel.newLook.hidden && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta, /2.88, skip 1/4)"], "skip/grid label missing");
    require(!panel.gridPreset.hidden && panel.gridPreset.enabled && panel.gridPreset.selectedSegment == -1, "custom grid should not force preset highlight");
    require(!panel.fastHistory.hidden && panel.fastHistory.enabled && panel.fastHistory.state == NSControlStateValueOff, "fast history toggle state wrong");
    require(!panel.frameSkip.hidden && panel.frameSkip.enabled && panel.frameSkip.selectedSegment == 1, "frame skip segment state wrong");
    require(!panel.skipRules.hidden && panel.skipRules.enabled && panel.skipRules.selectedSegment == 2, "skip quality segment state wrong");
    check_layout(panel.panel.contentView);
    [panel.fastHistory performClick:nil];
    require(read_lossy_grid().fastHistory && panel.fastHistory.state == NSControlStateValueOn, "fast history click failed");
    panel.skipRules.selectedSegment = 1;
    [panel changed:panel.skipRules];
    require(read_lossy_grid().skipRules == 1, "skip quality segment change failed");
    panel.frameSkip.selectedSegment = 0;
    [panel changed:panel.frameSkip];
    require(read_lossy_grid().frameSkip == 0 && panel.skipRules.hidden && !panel.skipRules.enabled,
            "turning off frame skip did not hide skip quality");
    panel.frameSkip.selectedSegment = 1;
    [panel changed:panel.frameSkip];
    require(read_lossy_grid().frameSkip == 4 && !panel.skipRules.hidden && panel.skipRules.enabled,
            "re-enabling frame skip did not restore skip quality");
    [panel.lossyGrid performClick:nil];
    require(panel.fastHistory.hidden && panel.gridPreset.hidden && panel.frameSkip.hidden && panel.skipRules.hidden
            && !panel.fastHistory.enabled && !panel.gridPreset.enabled && !panel.frameSkip.enabled && !panel.skipRules.enabled,
            "beta controls stayed visible/enabled");
    require(!panel.newLook.hidden && panel.newLook.enabled && panel.newLook.state == NSControlStateValueOn, "Beta discarded fine details preference");
    setenv("FSR4_LOSSY_GRID", "1", 1);
    [panel refresh];
    require(!panel.lossyGrid.hidden && !panel.lossyGrid.enabled && panel.lossyGrid.state == NSControlStateValueOn
            && panel.newLook.hidden && !panel.newLook.enabled && [panel.lossyGrid.toolTip containsString:@"FSR4_LOSSY_GRID=1"], "Beta pin ignored");
    unsetenv("FSR4_LOSSY_GRID");
    setenv("FSR4_NEW_LOOK", "0", 1);
    [panel refresh];
    require(!panel.newLook.hidden && !panel.newLook.enabled && panel.newLook.state == NSControlStateValueOff, "new-look pin ignored");
    panel.slider.doubleValue = .8;
    [panel changed:panel.slider];
    auto keys = read_kv(dist_path("panel.conf"));
    require(keys["new_look"] == "1" && keys["lossy_grid"] == "0" && keys["lossy_grid_div"] == "2.875"
            && keys["lossy_filter_width"] == "1.350" && keys["lossy_frame_skip"] == "4"
            && keys["lossy_fast_history"] == "1" && keys["lossy_skip_rules"] == "1",
            "Beta toggle or unrelated edit discarded the saved preferences");
    unsetenv("FSR4_NEW_LOOK");
    // Display sync, Auto VRR / FPS limiter, and 16x AF round-trip without touching panel.conf.
    require(panel.vsyncControl.selectedSegment == 0 && panel.fpsLimitControl.selectedSegment == 0
            && panel.aniso16.state == NSControlStateValueOff, "display defaults wrong");
    panel.vsyncControl.selectedSegment = 1; // Force On
    [panel displaySettingsChanged:panel.vsyncControl];
    panel.fpsLimitControl.selectedSegment = 1; // Auto VRR
    [panel displaySettingsChanged:panel.fpsLimitControl];
    [panel.aniso16 performClick:nil];
    {
        const auto ds = read_display_settings();
        require(ds.vsync == fsr4_display::VSyncMode::ForceOn && ds.fpsLimit == fsr4_display::kFpsAutoVrr
                && ds.anisotropy == 16, "display UI settings did not persist");
    }
    require(write_display_settings(fsr4_display::VSyncMode::Game, 72, 16), "custom FPS write failed");
    [panel refresh];
    require(panel.fpsLimitControl.selectedSegment == -1 && [panel.vrrHint.stringValue containsString:@"72"],
            "custom FPS limit not preserved/shown");
    panel.vsyncControl.selectedSegment = 2; // Force Off while preserving custom 72 fps
    [panel displaySettingsChanged:panel.vsyncControl];
    require(read_display_settings().fpsLimit == 72 && read_display_settings().vsync == fsr4_display::VSyncMode::ForceOff,
            "VSync click overwrote custom FPS limit");
    check_layout(panel.panel.contentView);
    for (NSView *view in panel.panel.contentView.subviews)
        require(NSContainsRect(panel.panel.contentView.bounds,view.frame), "panel control clipped");
    [panel.panel close];
    g_managed = true;
    panel = [PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    require(panel.globalPicker.numberOfItems == 8 && !panel.modeSlider, "managed mode menu missing");
    require(!panel.frameGeneration.enabled, "ANR unavailable before import");
    for (int profile : {2, 5, 7, 4, -1}) {
        [panel.globalPicker selectItemWithTag:profile];
        [panel changed:panel.globalPicker];
        require(global_profile() == profile, "panel did not change global profile");
        check_layout(panel.panel.contentView);
    }
    require(set_global_profile(5), "launcher change failed");
    [panel refresh];
    require(panel.globalPicker.selectedTag == 5, "external mode not picked up");
    [panel.pixelFix performClick:nil];
    require(panel.fixStrength.enabled == (panel.pixelFix.state == NSControlStateValueOn), "pixel fix state mismatch");
    require(global_profile() == 5, "pixel fix replaced global mode");
    [panel.panel close];
    require([NSFileManager.defaultManager removeItemAtPath:[NSString stringWithUTF8String:g_root.c_str()] error:&error], "fixture cleanup failed");
    puts("panel AppKit interactions/layout passed"); return 0;
} catch(const std::exception &e) { fprintf(stderr,"panel AppKit: %s\n",e.what()); return 1; } } }

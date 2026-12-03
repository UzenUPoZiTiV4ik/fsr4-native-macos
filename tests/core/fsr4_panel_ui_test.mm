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
        require(NSContainsRect(content.bounds, views[i].frame), "control outside the panel");
        for (NSUInteger j = 0; j < i; ++j)
            require(!NSIntersectsRect(views[i].frame, views[j].frame), "panel controls overlap");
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
                            "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP"}) unsetenv(key);
    PanelApp *panel=[PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    // Reduced-grid is on by default, unlocking Exact, Lossy, Lite and Lite Lossy with base weights.
    require(panel.modeSlider.numberOfTickMarks==4 && panel.modeSlider.allowsTickMarkValuesOnly && !panel.modeSlider.continuous,
            "mode slider is not discrete or applies while dragging");
    require(panel.modeSlider.minValue==0 && panel.modeSlider.maxValue==3, "mode slider bounds wrong");
    require([panel.modeExplanation.stringValue isEqual:kModeExplanation], "mode explanation hidden/changed");
    require(!NSIntersectsRect(panel.modeExplanation.frame,panel.slider.frame), "explanation overlaps sharpness");
    require(!NSIntersectsRect(panel.captureButton.frame,panel.captureMessage.frame), "capture controls overlap");
    require(panel.panel.contentView.bounds.size.height>=578, "new panel content is clipped");
    check_layout(panel.panel.contentView);
    require([panel.newLook.title isEqual:@"Experimental new-look"] && !panel.newLook.enabled
            && panel.newLook.state==NSControlStateValueOff, "new-look button/default wrong");
    require(!NSIntersectsRect(panel.newLook.frame,panel.profileHint.frame)
            && !NSIntersectsRect(panel.newLook.frame,panel.rcas.frame), "new-look controls overlap");
    choose_stop(panel, 2);
    float sharp,strength; bool rcas,fix; int profile;
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2, "Quality endpoint did not select Exact");
    panel.pixelFix.state=NSControlStateValueOn; choose_stop(panel, 5);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==6 && fix, "Lite stop lost the remembered fix");
    choose_stop(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && fix && panel.pixelFix.hidden, "Exact switch lost/used Lite fix");
    choose_stop(panel, 7);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==7 && !panel.newLook.enabled, "default RG Lite Lossy enabled new-look");
    require([panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy"], "default RG mode label wrong");
    require([panel.profileHint.stringValue containsString:@"Reduced-grid lossy"], "default RG hint missing");
    require(!read_kv(dist_path("panel.conf")).count("lossy_grid"), "panel save wrote implicit lossy_grid key");
    choose_stop(panel, 4);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==4 && !panel.newLook.enabled, "default RG Lossy failed");
    require([panel.profileHint.stringValue containsString:@"Reduced-grid lossy"], "Lossy RG hint missing");
    require(write_settings(.235f,false,8,false,.7f), "cannot save retired fixture"); [panel refresh];
    panel.slider.doubleValue=.3; [panel changed:panel.slider];
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==8 && fabs(sharp-.3)<.001 && !rcas && fabs(strength-.7)<.001, "unrelated edit replaced retired mode/settings");
    choose_stop(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && !rcas, "explicit recovery from tiled failed");
    // Explicit lossy_grid=0 restores legacy Lite Lossy + new-look interaction.
    g_has_lite_lossy=true;
    require(write_settings(.3f,false,7,false,.7f,0,0), "cannot save legacy new-look fixture"); [panel refresh];
    require(panel.newLook.enabled && panel.newLook.state==NSControlStateValueOff, "new-look not available for legacy Lite Lossy");
    [panel.newLook performClick:nil];
    require(read_new_look() && [panel.modeValue.stringValue containsString:@"new-look"], "new-look click did not apply");
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==7 && !rcas && fabs(strength-.7)<.001, "new-look click changed model/RCAS/fix strength");
    choose_stop(panel, 2);
    require(!panel.newLook.enabled && read_new_look(), "Exact used/discarded new-look preference");
    panel.slider.doubleValue=.4; [panel changed:panel.slider];
    require(read_new_look(), "sharpness discarded new-look preference");
    choose_stop(panel, 7);
    require(panel.newLook.enabled && read_new_look(), "legacy Lite Lossy did not restore new-look preference");
    [panel.newLook performClick:nil];
    require(!read_new_look() && ![panel.modeValue.stringValue containsString:@"new-look"], "new-look opt-out did not restore old mode");
    // Manual custom divisor/skip in panel.conf survive unrelated panel edits.
    require(write_settings(.4f, false, 7, false, .7f, 1, 1, 2.875f, 1.35f, 4), "cannot save manual grid overrides");
    [panel refresh];
    require(!panel.newLook.enabled && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (skip 1/4)"], "skip label missing");
    panel.slider.doubleValue = .8;
    [panel changed:panel.slider];
    auto keys = read_kv(dist_path("panel.conf"));
    require(keys["lossy_grid"] == "1" && keys["lossy_grid_div"] == "2.875"
            && keys["lossy_filter_width"] == "1.350" && keys["lossy_frame_skip"] == "4",
            "sharpness discarded manual reduced-grid overrides");
    check_layout(panel.panel.contentView);
    for (NSView *view in panel.panel.contentView.subviews)
        require(NSContainsRect(panel.panel.contentView.bounds,view.frame), "panel control clipped");
    [panel.panel close];
    require([NSFileManager.defaultManager removeItemAtPath:[NSString stringWithUTF8String:g_root.c_str()] error:&error], "fixture cleanup failed");
    puts("panel AppKit interactions/layout passed"); return 0;
} catch(const std::exception &e) { fprintf(stderr,"panel AppKit: %s\n",e.what()); return 1; } } }

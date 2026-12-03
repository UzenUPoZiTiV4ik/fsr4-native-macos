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

static void choose_item(NSPopUpButton *popup, NSInteger index) {
    [popup selectItemAtIndex:index];
    require([popup sendAction:popup.action to:popup.target], "popup action not delivered");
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
    require(panel.modeSlider.numberOfTickMarks==2 && panel.modeSlider.allowsTickMarkValuesOnly && !panel.modeSlider.continuous,
            "mode slider is not discrete or applies while dragging");
    require(panel.modeSlider.minValue==0 && panel.modeSlider.maxValue==1, "mode slider bounds wrong");
    require([panel.modeExplanation.stringValue isEqual:kModeExplanation], "mode explanation hidden/changed");
    require(!NSIntersectsRect(panel.modeExplanation.frame,panel.slider.frame), "explanation overlaps sharpness");
    require(!NSIntersectsRect(panel.captureButton.frame,panel.captureMessage.frame), "capture controls overlap");
    require(panel.panel.contentView.bounds.size.height>=578, "new panel content is clipped");
    check_layout(panel.panel.contentView);
    require([panel.lossyGrid.title isEqual:@"Reduced-grid lossy"] && panel.lossyGrid.accessibilityLabel.length
            && panel.lossyGrid.toolTip.length && !panel.lossyGrid.enabled && panel.lossyGrid.state == NSControlStateValueOff,
            "Lite reduced-grid button/default wrong");
    require(!panel.lossyGridDiv.enabled && [panel.lossyGridDiv.titleOfSelectedItem isEqual:@"Grid: Auto"]
            && !panel.lossyFrameSkip.enabled && [panel.lossyFrameSkip.titleOfSelectedItem isEqual:@"Skip: Off"],
            "grid popups not disabled at defaults");
    require([panel.newLook.title isEqual:@"Experimental new-look"] && !panel.newLook.enabled
            && panel.newLook.state==NSControlStateValueOff, "new-look button/default wrong");
    require(!NSIntersectsRect(panel.newLook.frame,panel.profileHint.frame)
            && !NSIntersectsRect(panel.newLook.frame,panel.rcas.frame), "new-look controls overlap");
    panel.modeSlider.doubleValue=0; [panel changed:panel.modeSlider];
    float sharp,strength; bool rcas,fix; int profile;
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2, "Quality endpoint did not select Exact");
    panel.modeSlider.doubleValue=1; panel.pixelFix.state=NSControlStateValueOn; [panel changed:panel.modeSlider];
    read_settings(sharp,rcas,profile,fix,strength); require(profile==6 && fix, "Lite stop lost the remembered fix");
    require(!panel.lossyGrid.enabled, "Lite with fix offered reduced-grid");
    panel.modeSlider.doubleValue=0; [panel changed:panel.modeSlider];
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && fix && panel.pixelFix.hidden, "Exact switch lost/used Lite fix");
    require(write_settings(.235f,false,8,false,.7f), "cannot save retired fixture"); [panel refresh];
    panel.slider.doubleValue=.3; [panel changed:panel.slider];
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==8 && fabs(sharp-.3)<.001 && !rcas && fabs(strength-.7)<.001, "unrelated edit replaced retired mode/settings");
    panel.modeSlider.doubleValue=0; [panel changed:panel.modeSlider];
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && !rcas, "explicit recovery from tiled failed");
    // Simulate an available optional Lite Lossy stop, then click the real control.
    g_has_lite_lossy=true; panel.modeSlider.maxValue=2; panel.modeSlider.numberOfTickMarks=3;
    require(write_settings(.3f,false,7,false,.7f,0), "cannot save new-look fixture"); [panel refresh];
    require(panel.newLook.enabled && panel.newLook.state==NSControlStateValueOff, "new-look not available for Lite Lossy");
    [panel.newLook performClick:nil];
    require(read_new_look() && [panel.modeValue.stringValue containsString:@"new-look"], "new-look click did not apply");
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==7 && !rcas && fabs(strength-.7)<.001, "new-look click changed model/RCAS/fix strength");
    panel.modeSlider.doubleValue=0; [panel changed:panel.modeSlider];
    require(!panel.newLook.enabled && read_new_look(), "Exact used/discarded new-look preference");
    panel.slider.doubleValue=.4; [panel changed:panel.slider];
    require(read_new_look(), "sharpness discarded new-look preference");
    panel.modeSlider.doubleValue=2; [panel changed:panel.modeSlider];
    require(panel.newLook.enabled && read_new_look(), "Lite Lossy did not restore new-look preference");
    if(const char *path=getenv("FSR4_PANEL_TEST_SNAPSHOT")) {
        const char *source=getenv("FSR4_PANEL_TEST_SOURCE");
        require(source!=nullptr,"snapshot needs the optional model fixture source");
        NSString *base=[NSString stringWithUTF8String:(g_root+"/build/fsr412_lossy").c_str()];
        require([NSFileManager.defaultManager createDirectoryAtPath:base withIntermediateDirectories:YES
            attributes:nil error:&error],"cannot create snapshot model fixture");
        for(const char *name:{"initializers-lite-lossy.bin","import.json"}) {
            NSString *from=[NSString stringWithUTF8String:(std::string(source)+"/build/fsr412_lossy/"+name).c_str()];
            NSString *to=[base stringByAppendingPathComponent:[NSString stringWithUTF8String:name]];
            require([NSFileManager.defaultManager copyItemAtPath:from toPath:to error:&error],"cannot copy snapshot model fixture");
        }
        [panel.panel close];[panel build];[panel.timer invalidate];[panel.panel orderOut:nil];
        require(panel.newLook.enabled && panel.modeSlider.numberOfTickMarks==3,"snapshot optional modes are wrong");
        [panel snapshot:[NSString stringWithUTF8String:path]];
    }
    [panel.newLook performClick:nil];
    require(!read_new_look() && ![panel.modeValue.stringValue containsString:@"new-look"], "new-look opt-out did not restore old mode");
    g_has402 = g_has_lossy2 = g_has_lite_lossy = true;
    panel.modeSlider.maxValue = 4;
    panel.modeSlider.numberOfTickMarks = 5;
    require(write_settings(.4f, false, 7, false, .7f, 1, 0, 0, 1.35f, 0), "cannot create reduced-grid fixture");
    [panel refresh];
    require(panel.lossyGrid.enabled && !panel.lossyGridDiv.enabled && !panel.lossyFrameSkip.enabled,
            "Lite Lossy did not offer the opt-in toggle");
    [panel.lossyGrid performClick:nil];
    require(read_kv(dist_path("panel.conf"))["lossy_grid"] == "1" && !panel.newLook.enabled && read_new_look(),
            "grid click failed to override, but preserve, new-look");
    require([panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (reduced-grid)"], "wrong grid mode label");
    require(panel.lossyGridDiv.enabled && panel.lossyFrameSkip.enabled, "active grid popups disabled");
    require([panel.lossyGridDiv.itemTitles isEqual:@[@"Grid: Auto", @"Quality (/2.5)", @"Balanced (/3.0)", @"Speed (/3.25)"]]
            && [panel.lossyFrameSkip.itemTitles isEqual:@[@"Skip: Off", @"Skip: 1 in 4", @"Skip: 1 in 3", @"Skip: 1 in 2"]],
            "wrong grid presets");
    const char *divisors[] = {"0.000", "2.500", "3.000", "3.250"};
    const char *skips[] = {"0", "4", "3", "2"};
    for (NSInteger index : {1, 2, 3, 0, 1}) {
        choose_item(panel.lossyGridDiv, index);
        choose_item(panel.lossyFrameSkip, index);
        auto keys = read_kv(dist_path("panel.conf"));
        require(keys["lossy_grid_div"] == divisors[index] && keys["lossy_frame_skip"] == skips[index]
                && keys["lossy_filter_width"] == "1.350" && keys["new_look"] == "1", "popup edit lost settings");
    }
    require([panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy (reduced-grid, skip 1/4)"], "skip label missing");
    for (int mode : {2, 3, 5}) {
        choose_stop(panel, mode);
        require(!panel.lossyGrid.enabled && panel.lossyGrid.state == NSControlStateValueOn && !panel.lossyGridDiv.enabled
                && !panel.lossyFrameSkip.enabled && ![panel.modeValue.stringValue containsString:@"reduced-grid"],
                "non-lossy stop used or discarded grid preference");
    }
    choose_stop(panel, 4);
    require(panel.lossyGrid.enabled && panel.lossyGridDiv.enabled && panel.lossyFrameSkip.enabled && !panel.newLook.enabled
            && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lossy (reduced-grid, skip 1/4)"], "Lossy stop ignored grid");
    [panel.lossyGrid performClick:nil];
    require([panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lossy"] && read_kv(dist_path("panel.conf"))["lossy_grid"] == "0",
            "Lossy opt-out failed");
    choose_stop(panel, 7);
    require(panel.newLook.enabled && [panel.modeValue.stringValue isEqual:@"FSR 4.1.2 Lite Lossy + new-look"],
            "grid opt-out did not restore new-look");
    require(write_settings(.4f, false, 7, false, .7f, -1, 1, 2.875f), "cannot save custom divisor");
    [panel refresh];
    require([panel.lossyGridDiv.titleOfSelectedItem containsString:@"2.875"], "manual divisor shown as preset");
    panel.slider.doubleValue = .8;
    [panel changed:panel.slider];
    require(read_kv(dist_path("panel.conf"))["lossy_grid_div"] == "2.875", "sharpness discarded manual divisor");
    [panel.lossyGrid performClick:nil];
    require(panel.newLook.enabled && read_new_look(), "Lite Lossy opt-out lost new-look");
    check_layout(panel.panel.contentView);
    for (NSView *view in panel.panel.contentView.subviews)
        require(NSContainsRect(panel.panel.contentView.bounds,view.frame), "panel control clipped");
    [panel.panel close];
    require([NSFileManager.defaultManager removeItemAtPath:[NSString stringWithUTF8String:g_root.c_str()] error:&error], "fixture cleanup failed");
    puts("panel AppKit interactions/layout passed"); return 0;
} catch(const std::exception &e) { fprintf(stderr,"panel AppKit: %s\n",e.what()); return 1; } } }

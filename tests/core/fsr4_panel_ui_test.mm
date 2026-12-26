// SPDX-License-Identifier: MIT
// Native AppKit interaction/layout check; no game, hook or Windows DLL.
#define main fsr4_panel_app_main
#include "../../tools/crossover/panel_app.mm"
#undef main
#include <stdexcept>

static void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

static void choose_mode(PanelApp *panel, int profile) {
    require([panel.modePicker selectItemWithTag:profile], "mode is missing from the list");
    [panel changed:panel.modePicker];
}
static void check_layout(PanelApp *panel);
static bool lists_mode(PanelApp *panel, int profile) { return [panel.modePicker indexOfItemWithTag:profile] >= 0; }
static bool can_pick(PanelApp *panel, int profile) { return [panel.modePicker.menu itemWithTag:profile].enabled; }

// The visible controls sit in nested stack views, so compare them in window coordinates.
static void collect_controls(NSView *view, NSMutableArray<NSView *> *controls) {
    if (view.hidden) return;
    if ([view isKindOfClass:NSControl.class]) { [controls addObject:view]; return; }
    for (NSView *child in view.subviews) collect_controls(child, controls);
}

static void check_russian_tips(PanelApp *panel) {
    [panel refresh]; check_layout(panel);
    NSMutableArray<NSView *> *controls = [NSMutableArray array];
    collect_controls(panel.stack, controls);
    for (NSView *control in controls) {
        if (!control.toolTip.length || [control isKindOfClass:NSTextField.class]) continue;
        require([control.toolTip rangeOfString:@"[а-яё]{3}" options:NSRegularExpressionSearch].location != NSNotFound,
                [@"untranslated tooltip: " stringByAppendingString:control.toolTip].UTF8String);
    }
}

static void check_layout(PanelApp *panel) {
    NSView *content = panel.panel.contentView;
    [content layoutSubtreeIfNeeded];
    NSMutableArray<NSView *> *controls = [NSMutableArray array];
    collect_controls(panel.stack, controls);
    require(controls.count > 0, "the panel is empty");
    for (NSUInteger i = 0; i < controls.count; ++i) {
        // Compare without the space AppKit reserves for shadows and focus rings.
        const NSRect frame = [content convertRect:[controls[i] alignmentRectForFrame:controls[i].frame] fromView:controls[i].superview];
        require(NSContainsRect(NSInsetRect(content.bounds, -.5, -.5), frame), "control outside the panel");
        for (NSUInteger j = 0; j < i; ++j) {
            const NSRect other = [content convertRect:[controls[j] alignmentRectForFrame:controls[j].frame] fromView:controls[j].superview];
            require(!NSIntersectsRect(NSInsetRect(frame, .5, .5), NSInsetRect(other, .5, .5)), "panel controls overlap");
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
    setenv("FSR4_PANEL_LANG", "en", 1);
    for (const char *key : {"FSR4_PROFILE", "FSR4_LOSSY2_WEIGHTS", "FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV",
                            "FSR4_LOSSY_FILTER_WIDTH", "FSR4_LOSSY_FRAME_SKIP",
                            "FSR4_LOSSY_FAST_HISTORY", "FSR4_LOSSY_SKIP_RULES", "FSR4_NEW_LOOK",
                            "FSR4_VSYNC", "FSR4_FPS_LIMIT", "FSR4_ANISO", "FSR4_DISPLAY_SETTINGS"}) unsetenv(key);
    PanelApp *panel=[PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    // The compact view is small. The full view may grow, but stays shorter than the old 776 points.
    panel.expanded = NO; [panel refresh]; check_layout(panel);
    require(panel.details.hidden && NSHeight(panel.panel.frame) <= 280 && NSWidth(panel.panel.frame) == 344, "compact panel is too large");
    const CGFloat top = NSMaxY(panel.panel.frame);
    panel.expanded = YES; [panel refresh];
    require(!panel.details.hidden && NSHeight(panel.panel.frame) > 280, "full view did not open");
    require(fabs(NSMaxY(panel.panel.frame) - top) < 1, "the panel moved while opening");
    // Without optional weights, the FSR part offers just Full and Lite.
    require(lists_mode(panel, 2) && lists_mode(panel, 5) && !lists_mode(panel, 4) && !lists_mode(panel, 7), "wrong default FSR modes");
    require([[panel.modePicker.menu itemWithTag:2].title isEqual:@"FSR 4 Full"], "Full has a confusing name");
    require(!lists_mode(panel, 3) && !lists_mode(panel, 8), "retired modes are still offered");
    require([panel.modePicker.toolTip containsString:kModeExplanation], "mode explanation hidden/changed");
    // This test binary has no bundled MetalFX check, so both variants stay unavailable.
    require(lists_mode(panel, kMetalFXV4) && lists_mode(panel, kMetalFXBBR) && !can_pick(panel, kMetalFXV4) && !can_pick(panel, kMetalFXBBR),
            "unchecked MetalFX variants can be picked");
    check_layout(panel);
    require(read_new_look() && !lossy_grid_enabled(), "missing keys did not select stable Lossy defaults");
    require([panel.lossyGrid.title isEqual:@"Fast Beta mode"] && panel.lossyGrid.hidden && !panel.lossyGrid.enabled
            && panel.lossyGrid.state==NSControlStateValueOff, "Beta visible/available on ordinary Lite");
    require([panel.newLook.title isEqual:@"Preserve fine details"] && panel.newLook.hidden && !panel.newLook.enabled
            && panel.newLook.state==NSControlStateValueOff, "fine-details button/default wrong");
    require(panel.fastHistory.hidden && panel.gridPreset.hidden && panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta controls visible on ordinary Lite");
    choose_mode(panel, 2);
    float sharp,strength; bool rcas,fix; int profile;
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2, "the list did not select Full");
    check_layout(panel);
    panel.pixelFix.state=NSControlStateValueOn; choose_mode(panel, 5);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==6 && fix, "Lite lost the remembered fix");
    check_layout(panel);
    choose_mode(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && fix && panel.pixelFix.hidden, "Full lost/used the Lite fix");
    g_has_lite_lossy = true;
    [panel refresh];
    choose_mode(panel, 7);
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile == 7 && !panel.newLook.hidden && panel.newLook.enabled && panel.newLook.state == NSControlStateValueOn,
            "stable Lite Lossy did not enable fine details");
    require(!panel.lossyGrid.hidden && panel.lossyGrid.enabled && panel.lossyGrid.state == NSControlStateValueOff, "Beta not opt-in");
    require(panel.fastHistory.hidden && panel.gridPreset.hidden && panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta controls visible while Beta is off");
    check_layout(panel);
    require(!read_kv(dist_path("panel.conf")).count("lossy_grid"), "panel save wrote implicit lossy_grid key");
    [panel.lossyGrid performClick:nil];
    require(read_kv(dist_path("panel.conf"))["lossy_grid"] == "1" && panel.newLook.hidden && !panel.newLook.enabled
            && panel.newLook.state == NSControlStateValueOff && read_new_look(), "Beta discarded or showed fine details");
    require(!panel.fastHistory.hidden && !panel.gridPreset.hidden && panel.gridPreset.selectedSegment == 1
            && !panel.frameSkip.hidden && panel.skipRules.hidden,
            "Beta on with skip off did not show Auto grid or hide skip quality");
    require([panel.modeDescription isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta)"], "Fast Beta label missing");
    require([panel.lossyGrid.toolTip containsString:@"Beta 3"], "Beta tooltip missing explanation");
    check_layout(panel);
    panel.gridPreset.selectedSegment = 3; // Max (/5)
    [panel changed:panel.gridPreset];
    require(fabsf(read_lossy_grid().gridDiv - 5.0f) < 0.01f
            && [panel.modeDescription isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta, /5)"],
            "Beta 3 /5 grid preset click failed");
    panel.gridPreset.selectedSegment = 1; // Back to Auto
    [panel changed:panel.gridPreset];
    require(read_lossy_grid().gridDiv == 0.0f
            && [panel.modeDescription isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta)"],
            "Beta 3 Auto grid restore failed");
    require(lists_mode(panel, 4) && [[panel.modePicker.menu itemWithTag:4].title isEqual:@"FSR 4 Lossy · Beta"], "Beta did not unlock Full Lossy");
    choose_mode(panel, 4);
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==4 && panel.newLook.hidden && !panel.newLook.enabled && !panel.lossyGrid.hidden && panel.lossyGrid.enabled,
            "Full Lossy Beta toggle unavailable");
    check_layout(panel);
    [panel.lossyGrid performClick:nil];
    require(read_kv(dist_path("panel.conf"))["lossy_grid"] == "0" && !offers_profile(4) && lists_mode(panel, 7),
            "turning off Beta did not restore the stable list");
    require(write_settings(.235f,false,8,false,.7f), "cannot save retired fixture"); [panel refresh];
    panel.slider.doubleValue=.3; [panel changed:panel.slider];
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==8 && fabs(sharp-.3)<.001 && !rcas && fabs(strength-.7)<.001, "unrelated edit replaced retired mode/settings");
    require(panel.modePicker.selectedTag == 8 && !can_pick(panel, 8), "retired mode is hidden or can be picked again");
    choose_mode(panel, 2);
    read_settings(sharp,rcas,profile,fix,strength); require(profile==2 && !rcas, "explicit recovery from tiled failed");
    require(!lists_mode(panel, 8), "retired mode stayed in the list");
    // FSR 4.0.2 left the list, but a saved or FSR4_PROFILE choice keeps working and stays visible.
    require(write_settings(.3f,false,3,false,.7f), "cannot save FSR 4.0.2 fixture"); [panel refresh];
    require(panel.modePicker.selectedTag == 3 && [panel.modePicker.title isEqual:@"FSR 4.0.2"] && !can_pick(panel, 3), "saved FSR 4.0.2 is not shown");
    panel.slider.doubleValue=.35; [panel changed:panel.slider];
    require(read_kv(dist_path("panel.conf"))["profile"] == "fsr4", "sharpness replaced FSR 4.0.2");
    // MetalFX: the panel saves the hook's names and hides everything that belongs to the FSR pass.
    [panel.availableMetalFX addObjectsFromArray:@[@(kMetalFXV4), @(kMetalFXBBR)]];
    panel.modeListContents = nil; [panel refresh];
    require(can_pick(panel, kMetalFXV4) && can_pick(panel, kMetalFXBBR), "checked MetalFX variants stayed unavailable");
    for (int metalFX : {kMetalFXV4, kMetalFXBBR}) {
        choose_mode(panel, metalFX);
        require(!lists_mode(panel, 3), "FSR 4.0.2 can be picked again");
        require(read_kv(dist_path("panel.conf"))["profile"] == (metalFX == kMetalFXV4 ? "metalfx-v4" : "metalfx-bbr"), "wrong MetalFX name saved");
        require(panel.modePicker.selectedTag == metalFX && panel.profileHint.stringValue.length, "MetalFX is not selected or explained");
        require(panel.slider.hidden && panel.sharpVal.hidden && panel.rcas.hidden && panel.captureButton.hidden && panel.pixelFix.hidden
                && panel.lossyGrid.hidden && panel.newLook.hidden, "FSR controls visible with MetalFX");
        check_layout(panel);
        // Another control must not reset the choice.
        [panel changed:panel.lossyGrid];
        read_settings(sharp,rcas,profile,fix,strength);
        require(profile == metalFX && fabs(sharp-.35)<.001 && !rcas, "unrelated edit replaced MetalFX or FSR settings");
    }
    {
        const std::string statusPath = dist_path("status.conf");
        auto publish = [&](const char *reason) {
            FILE *status = fopen(statusPath.c_str(), "w"); require(status, "cannot write status fixture");
            fprintf(status, "active=1\nreason=%s\nmodel=metalfx\nfsr_version=metalfx\npreset=quality\nprofile=metalfx-bbr\n"
                            "rw=1280\nrh=720\nuw=1920\nuh=1080\nframe_ms=16.7\nt=%ld\n", reason, (long)time(NULL));
            fclose(status); [panel refresh]; check_layout(panel);
        };
        publish("");
        require(panel.headline.hidden && !panel.fpsValue.hidden && [panel.status.stringValue containsString:@"MetalFX BBR active"], "running BBR is not reported");
        publish("warming up");
        require(!panel.headline.hidden && !panel.fpsValue.hidden && [panel.headline.stringValue containsString:@"Starting MetalFX BBR"]
                && [panel.status.stringValue containsString:@"System MetalFX active"], "BBR start is not reported");
        publish("unavailable");
        require([panel.headline.stringValue containsString:@"did not start"], "failed BBR is not reported");
        panel.expanded = NO; [panel refresh]; check_layout(panel);
        require(NSHeight(panel.panel.frame) <= 280, "compact MetalFX view is too large");
        panel.expanded = YES;
        require(unlink(statusPath.c_str()) == 0, "cannot remove status fixture");
    }
    choose_mode(panel, 2);
    require(!panel.slider.hidden && !panel.rcas.hidden && !panel.captureButton.hidden, "FSR controls did not return");
    // An explicit new-look opt-out survives unrelated edits and profile switches.
    require(write_settings(.3f,false,7,false,.7f,0,0), "cannot save legacy new-look fixture"); [panel refresh];
    require(!panel.newLook.hidden && panel.newLook.enabled && panel.newLook.state==NSControlStateValueOff, "fine details not available for Lite Lossy");
    [panel.newLook performClick:nil];
    require(read_new_look() && [panel.modeDescription containsString:@"fine details"], "fine details click did not apply");
    read_settings(sharp,rcas,profile,fix,strength);
    require(profile==7 && !rcas && fabs(strength-.7)<.001, "fine details click changed model/RCAS/fix strength");
    choose_mode(panel, 2);
    require(panel.newLook.hidden && !panel.newLook.enabled && read_new_look(), "Full used/discarded fine details preference");
    panel.slider.doubleValue=.4; [panel changed:panel.slider];
    require(read_new_look(), "sharpness discarded fine details preference");
    choose_mode(panel, 7);
    require(!panel.newLook.hidden && panel.newLook.enabled && read_new_look(), "Lite Lossy did not restore fine details preference");
    [panel.newLook performClick:nil];
    require(!read_new_look() && ![panel.modeDescription containsString:@"fine details"], "fine details opt-out did not restore base label");
    // Manual custom divisor/skip in panel.conf survive unrelated panel edits.
    require(write_settings(.4f, false, 7, false, .7f, 1, 1, 2.875f, 1.35f, 4, 0, 2), "cannot save manual grid overrides");
    [panel refresh];
    require(panel.newLook.hidden && [panel.modeDescription isEqual:@"FSR 4.1.2 Lite Lossy (Fast Beta, /2.88, skip 1/4)"], "skip/grid label missing");
    require(!panel.gridPreset.hidden && panel.gridPreset.enabled && panel.gridPreset.selectedSegment == -1, "custom grid should not force preset highlight");
    require(!panel.fastHistory.hidden && panel.fastHistory.enabled && panel.fastHistory.state == NSControlStateValueOff, "fast history toggle state wrong");
    require(!panel.frameSkip.hidden && panel.frameSkip.enabled && panel.frameSkip.selectedSegment == 1, "frame skip segment state wrong");
    require(!panel.skipRules.hidden && panel.skipRules.enabled && panel.skipRules.selectedSegment == 2, "skip quality segment state wrong");
    check_layout(panel);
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
    check_layout(panel);
    require(write_settings(.4f, false, 7, false, .7f, 1, 1, 0.f, 1.35f, 4, 1, 0), "cannot save the largest layout");
    [panel refresh]; check_layout(panel);
    require(NSHeight(panel.panel.frame) < 640, "the full panel is too tall");
    setenv("FSR4_PANEL_LANG", "ru", 1);
    [panel refresh];
    require([panel.headline.stringValue isEqual:@"Игра ещё не запускалась с FSR 4"], "Russian text missing");
    [panel.panel close];
    // Every hint of a Russian panel is in Russian, in each group of modes.
    panel = [PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    panel.expanded = YES;
    for (int profile : {7, 5, kMetalFXBBR}) for (int beta : {0, 1}) {
        require(write_settings(.4f, true, profile, false, .7f, 1, beta, 0.f, 1.35f, 4, 1, 0), "cannot save Russian fixture");
        check_russian_tips(panel);
    }
    fprintf(stdout, "Russian panel hints passed\n");
    [panel.panel close];
    setenv("FSR4_PANEL_LANG", "en", 1);
    g_managed = true;
    panel = [PanelApp new]; [panel build]; [panel.timer invalidate]; [panel.panel orderOut:nil];
    require(panel.modePicker.numberOfItems == 8, "managed mode menu missing");
    require(!panel.frameGeneration.enabled, "ANR unavailable before import");
    for (int profile : {2, 5, 7, 4, -1}) {
        [panel.modePicker selectItemWithTag:profile];
        [panel changed:panel.modePicker];
        require(global_profile() == profile, "panel did not change global profile");
        check_layout(panel);
    }
    require(set_global_profile(5), "launcher change failed");
    [panel refresh];
    require(panel.modePicker.selectedTag == 5, "external mode not picked up");
    [panel.pixelFix performClick:nil];
    require(panel.fixStrength.enabled == (panel.pixelFix.state == NSControlStateValueOn), "pixel fix state mismatch");
    require(global_profile() == 5, "pixel fix replaced global mode");
    [panel.panel close];
    require([NSFileManager.defaultManager removeItemAtPath:[NSString stringWithUTF8String:g_root.c_str()] error:&error], "fixture cleanup failed");
    puts("panel AppKit interactions/layout passed"); return 0;
} catch(const std::exception &e) { fprintf(stderr,"panel AppKit: %s\n",e.what()); return 1; } } }

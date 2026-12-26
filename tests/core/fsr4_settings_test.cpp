// SPDX-License-Identifier: MIT
// Run each mode in a fresh process because environment defaults load once.
#include "../../src/live/fsr4_live.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

static void check(bool condition,const char *message) {if(!condition) throw std::runtime_error(message);}
static int profile() {int value=-1;fsr4_live_get_profile(&value);return value;}
static int new_look() {int value=-1;fsr4_live_get_new_look(&value);return value;}
static void check_grid(int enabled, float div, float width, int skip, int fastHistory = 1, int skipRules = 0) {
    int actualEnabled = -1, actualSkip = -1, actualFast = -1, actualRules = -1;
    float actualDiv = -1, actualWidth = -1;
    fsr4_live_get_lossy_grid(&actualEnabled);
    fsr4_live_get_lossy_grid_params(&actualDiv, &actualWidth, &actualSkip);
    fsr4_live_get_lossy_grid_beta2(&actualFast, &actualRules);
    check(actualEnabled == enabled, "wrong reduced-grid preference");
    check(actualDiv == div, "wrong reduced-grid divisor");
    check(actualWidth == width, "wrong reduced-grid filter width");
    check(actualSkip == skip, "wrong reduced-grid frame skip");
    check(actualFast == fastHistory, "wrong reduced-grid fast history");
    check(actualRules == skipRules, "wrong reduced-grid skip rules");
}
static void set_grid_param_env() {
    setenv("FSR4_LOSSY_GRID_DIV", "3.25", 1);
    setenv("FSR4_LOSSY_FILTER_WIDTH", "1.35", 1);
    setenv("FSR4_LOSSY_FRAME_SKIP", "4", 1);
    setenv("FSR4_LOSSY_FAST_HISTORY", "0", 1);
    setenv("FSR4_LOSSY_SKIP_RULES", "light", 1);
}
static void clear_grid_env() {
    for (const char *key : {"FSR4_LOSSY_GRID", "FSR4_LOSSY_GRID_DIV", "FSR4_LOSSY_FILTER_WIDTH",
                            "FSR4_LOSSY_FRAME_SKIP", "FSR4_LOSSY_FAST_HISTORY", "FSR4_LOSSY_SKIP_RULES"})
        unsetenv(key);
}
static void sharpness(float expected,int enabled) {
    float value=-1;int rcas=-1;fsr4_live_get_sharpness(&value,&rcas);
    check(std::fabs(value-expected)<.0001f && rcas==enabled,"sharpness/RCAS preference changed unexpectedly");
}
static void write(const std::string &path,const char *data) {
    FILE *file=std::fopen(path.c_str(),"w");check(file,"cannot create settings fixture");
    bool ok=std::fputs(data,file)>=0;if(std::fclose(file))ok=false;check(ok,"cannot save settings fixture");
}
static void poll() {std::this_thread::sleep_for(std::chrono::milliseconds(550));}

int main(int argc,char **argv) {try {
    if(argc!=2) return 2;
    clear_grid_env();
    unsetenv("FSR4_NEW_LOOK");
    setenv("FSR4_SETTINGS","none",1);unsetenv("FSR4_PROFILE");unsetenv("FSR4_VERSION");
    if(!std::strcmp(argv[1],"default")) {
        check(profile()==5,"FSR 4.1.2 default is not INT8 Lite");
        check(new_look() == 1, "new-look did not default on");
        check_grid(0, 0, 0, 0);
        fsr4_live_get_lossy_grid(nullptr);
        fsr4_live_get_lossy_grid_params(nullptr, nullptr, nullptr);
        fsr4_live_get_lossy_grid_beta2(nullptr, nullptr);
        fsr4_live_set_profile(0);check(profile()==0,"in-memory Exact switch failed");
    } else if(!std::strcmp(argv[1],"environment")) {
        char temporary[] = "/tmp/fsr4-settings-env-XXXXXX";
        check(mkdtemp(temporary), "cannot create environment fixture directory");
        const std::string path = std::string(temporary) + "/panel.conf";
        write(path, "lossy_grid=0\nnew_look=1\n");
        setenv("FSR4_SETTINGS", path.c_str(), 1);
        setenv("FSR4_LOSSY_GRID", "1", 1);
        setenv("FSR4_NEW_LOOK", "0", 1);
        set_grid_param_env();
        setenv("FSR4_PROFILE","exact",1);check(profile()==0,"environment Exact preference was ignored");
        check_grid(1, 3.25f, 1.35f, 4, 0, 2);
        check(new_look() == 0, "FSR4_NEW_LOOK=0 did not override panel.conf");
        fsr4_live_set_sharpness(.6f, 1);
        std::ifstream saved(path);
        const std::string contents(std::istreambuf_iterator<char>(saved), {});
        check(contents.find("lossy_grid=0\n") != std::string::npos && contents.find("new_look=1\n") != std::string::npos,
              "live setter persisted the environment pins over saved preferences");
        clear_grid_env();
        unsetenv("FSR4_NEW_LOOK");
        check_grid(1, 3.25f, 1.35f, 4, 0, 2);
        check(new_look() == 0, "live new-look pin was not kept for the session");
        unlink(path.c_str());
        rmdir(temporary);
    } else if(!std::strcmp(argv[1],"environment-fast")) {
        setenv("FSR4_LOSSY_GRID", "0", 1);
        setenv("FSR4_LOSSY_GRID_DIV", "3.25!", 1);
        setenv("FSR4_LOSSY_FILTER_WIDTH", "inf", 1);
        setenv("FSR4_LOSSY_FRAME_SKIP", "1", 1);
        setenv("FSR4_PROFILE","exact-fast",1);check(profile()==2,"environment Exact Fast preference was ignored");
        check_grid(0, 0, 0, 0);
    } else if(!std::strcmp(argv[1],"model")) {
        // The FSR 4.0 mode routes to the old model unless the bottle pins a version.
        check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"default model is not 4.1.2");
        fsr4_live_set_profile(3);check(profile()==3,"FSR 4.0 mode switch failed");
        check(!std::strcmp(fsr4_live_model_version(),"4.0.2"),"FSR 4.0 mode did not select 4.0.2");
        setenv("FSR4_VERSION","4.1.1",1);check(!std::strcmp(fsr4_live_model_version(),"4.0.2"),"4.1.1 install ignored the FSR 4.0 mode");
        fsr4_live_set_profile(2);check(!std::strcmp(fsr4_live_model_version(),"4.1.1"),"Exact Fast did not return to 4.1.1");
        fsr4_live_set_profile(5);check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"INT8 Lite did not select 4.1.2");
        setenv("FSR4_VERSION","4.1.2",1);check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"4.1.2 install did not accept INT8 Lite");
        fsr4_live_set_profile(1);check(!std::strcmp(fsr4_live_model_version(),"4.1.1"),"legacy Lite preference did not keep its 4.1.1 model");
        for(int id : {7,8}) {
            fsr4_live_set_profile(id);check(profile()==id,"Lite Lossy live ID was rejected");
            check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"Lite Lossy routed to a legacy model");
            setenv("FSR4_VERSION","4.1.1",1);
            check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"4.1.1 environment routed Lite Lossy to legacy");
            setenv("FSR4_VERSION","4.1.2",1);
            fsr4_live_set_sharpness(.6f,0);check(profile()==id,"sharpness setter discarded Lite Lossy ID");
            fsr4_live_set_profile(12);check(profile()==id,"out-of-range profile 12 was accepted");
            fsr4_live_set_profile(-1);check(profile()==id,"negative profile was accepted");
        }
        fsr4_live_set_profile(5);
        setenv("FSR4_VERSION","4.0.2",1);check(!std::strcmp(fsr4_live_model_version(),"4.0.2"),"FSR4_VERSION=4.0.2 was not honoured");
    } else if(!std::strcmp(argv[1],"netal")) {
        for(const char *name : {"netal","dlss","9"}) {
            setenv("FSR4_PROFILE",name,1);
            fsr4_live_set_profile(9);check(profile()==9,"Netal profile rejected");
            check(!std::strcmp(fsr4_live_model_version(),"netal"),"Netal routed to FSR");
        }
        fsr4_live_set_sharpness(.6f,0);check(profile()==9,"sharpness discarded Netal");
        fsr4_live_set_profile(5);check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"Netal to FSR switch failed");
        fsr4_live_set_profile(9);setenv("FSR4_VERSION","4.0.2",1);
        check(!std::strcmp(fsr4_live_model_version(),"4.0.2"),"legacy pin not honoured");
    } else if(!std::strcmp(argv[1],"metalfx")) {
        for(int id : {FSR4_PROFILE_METALFX_V4,FSR4_PROFILE_METALFX_BBR}) {
            fsr4_live_set_profile(id);check(profile()==id,"MetalFX profile rejected");
            check(!std::strcmp(fsr4_live_model_version(),"metalfx"),"MetalFX routed to FSR");
            fsr4_live_set_sharpness(.6f,0);check(profile()==id,"sharpness discarded MetalFX");
        }
        fsr4_live_set_profile(5);check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"MetalFX to FSR switch failed");
    } else if(!std::strcmp(argv[1],"environment-metalfx")) {
        setenv("FSR4_PROFILE","metalfx-bbr",1);check(profile()==FSR4_PROFILE_METALFX_BBR,"environment MetalFX BBR preference was ignored");
    } else if(!std::strcmp(argv[1],"legacy-default")) {
        setenv("FSR4_VERSION","4.1.1",1);check(profile()==1,"explicit 4.1.1 default is not Lossy");
        check(!std::strcmp(fsr4_live_model_version(),"4.1.1"),"explicit 4.1.1 default did not select 4.1.1");
    } else if(!std::strcmp(argv[1],"environment-fsr4")) {
        setenv("FSR4_PROFILE","fsr4",1);check(profile()==3,"environment FSR 4.0 preference was ignored");
    } else if(!std::strcmp(argv[1],"environment-lossy2")) {
        setenv("FSR4_PROFILE","lossy2",1);check(profile()==4,"environment Lite 2 preference was ignored");
    } else if(!std::strcmp(argv[1],"environment-int8-lite")) {
        setenv("FSR4_PROFILE","int8-lite",1);check(profile()==5,"environment INT8 Lite preference was ignored");
        check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"named INT8 Lite did not select 4.1.2");
    } else if(!std::strcmp(argv[1],"environment-int8-lite-lossy") ||
              !std::strcmp(argv[1],"environment-lite-lossy") || !std::strcmp(argv[1],"environment-7") ||
              !std::strcmp(argv[1],"environment-int8-lite-lossy-tiled") ||
              !std::strcmp(argv[1],"environment-lite-lossy-tiled") || !std::strcmp(argv[1],"environment-8")) {
        const char *name=argv[1]+std::strlen("environment-");
        const int expected=std::strstr(name,"tiled") || !std::strcmp(name,"8") ? 8 : 7;
        setenv("FSR4_PROFILE",name,1);check(profile()==expected,"environment Lite Lossy preference was ignored");
        check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"named/numeric Lite Lossy did not select 4.1.2");
    } else if(!std::strcmp(argv[1],"file")) {
        char temporary[]="/tmp/fsr4-settings-XXXXXX";
        check(mkdtemp(temporary),"cannot create fixture directory");
        const std::string path=std::string(temporary)+"/panel.conf";
        write(path,"sharpness=0.200\nrcas=1\nprofile=exact\n");
        set_grid_param_env();
        setenv("FSR4_SETTINGS",path.c_str(),1);setenv("FSR4_PROFILE","lossy",1);
        check(profile()==0,"saved profile did not override environment default");sharpness(.2f,1);
        check_grid(0, 3.25f, 1.35f, 4, 0, 2);
        clear_grid_env();
        fsr4_live_set_profile(1);check(profile()==1,"Lossy switch failed");sharpness(.2f,1);
        fsr4_live_set_sharpness(.6f,0);check(profile()==1,"sharpness setter discarded Lossy preference");sharpness(.6f,0);
        fsr4_live_set_profile(77);check(profile()==1,"invalid profile was accepted");
        fsr4_live_set_profile(2);check(profile()==2,"Exact Fast switch failed");sharpness(.6f,0);
        fsr4_live_set_profile(1);
        struct stat state={};check(!stat(path.c_str(),&state),"cannot inspect fixture");
        timespec times[2]={state.st_atimespec,{state.st_mtime,1000000}};
        write(path,"sharpness=0.300\nrcas=1\nprofile=exact\n");
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot set fixture timestamp");poll();
        check(profile()==0,"getter did not reload panel profile");sharpness(.3f,1);
        // Same mtime second, different nanoseconds: rapid UI changes must
        // still be seen by a later frame even after the first file was read.
        write(path,"sharpness=0.300\nrcas=1\nprofile=lossy\n");times[1].tv_nsec=2000000;
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update fixture timestamp");poll();
        check(profile()==1,"same-second profile change was missed");sharpness(.3f,1);
        write(path,"sharpness=0.300\nrcas=1\nprofile=exact-fast\n");times[1].tv_nsec=3000000;
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update fixture timestamp");poll();
        check(profile()==2,"saved Exact Fast profile was not loaded");
        write(path,"sharpness=0.300\nrcas=1\nprofile=fsr4\n");times[1].tv_nsec=4000000;
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update fixture timestamp");poll();
        check(profile()==3,"saved FSR 4.0 mode was not loaded");
        write(path,"sharpness=0.300\nrcas=1\nprofile=lossy2\n");times[1].tv_nsec=5000000;
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update fixture timestamp");poll();
        check(profile()==4,"saved Lite 2 profile was not loaded");
        write(path,"sharpness=0.300\nrcas=1\nprofile=int8-lite\n");times[1].tv_nsec=6000000;
        check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update fixture timestamp");poll();
        check(profile()==5,"saved INT8 Lite profile was not loaded");
        check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"saved INT8 Lite did not select 4.1.2");
        fsr4_live_set_profile(5);
        FILE *saved=std::fopen(path.c_str(),"r");check(saved,"cannot reopen fixture");
        char text[128]={};std::fread(text,1,sizeof text-1,saved);std::fclose(saved);
        check(std::strstr(text,"profile=int8-lite\n")!=nullptr,"INT8 Lite profile was not saved by name");
        for(int id : {7,8}) {
            const char *name=id==7?"int8-lite-lossy":"int8-lite-lossy-tiled";
            const std::string fixture=std::string("sharpness=0.300\nrcas=1\nprofile=")+name+"\n";
            write(path,fixture.c_str());times[1].tv_nsec=id*1000000;
            check(!utimensat(AT_FDCWD,path.c_str(),times,0),"cannot update Lossy fixture timestamp");poll();
            check(profile()==id,"saved Lite Lossy profile was not loaded");sharpness(.3f,1);
            check(!std::strcmp(fsr4_live_model_version(),"4.1.2"),"saved Lite Lossy selected legacy model");
            fsr4_live_set_sharpness(.7f,0);check(profile()==id,"sharpness update discarded saved Lite Lossy");
            fsr4_live_set_profile(id);
            saved=std::fopen(path.c_str(),"r");check(saved,"cannot reopen Lossy fixture");
            std::memset(text,0,sizeof text);std::fread(text,1,sizeof text-1,saved);std::fclose(saved);
            const std::string setting=std::string("profile=")+name+"\n";
            check(std::strstr(text,setting.c_str())!=nullptr,"Lite Lossy profile was not saved by canonical name");
        }
        for(int id : {FSR4_PROFILE_METALFX_V4,FSR4_PROFILE_METALFX_BBR}) {
            const std::string setting=std::string("profile=")+(id==FSR4_PROFILE_METALFX_V4?"metalfx-v4":"metalfx-bbr")+"\n";
            write(path,setting.c_str());poll();
            check(profile()==id,"saved MetalFX profile was not loaded");
            fsr4_live_set_sharpness(.7f,0);
            std::ifstream savedMetalFX(path);
            const std::string metalfx(std::istreambuf_iterator<char>(savedMetalFX), {});
            check(metalfx.find(setting)!=std::string::npos,"MetalFX profile was not saved by name");
        }
        write(path,"sharpness=0.300\nrcas=1\nprofile=int8-lite-lossy\nnew_look=0\n");poll();
        check(profile() == 7 && new_look() == 0, "new-look opt-out not loaded");
        fsr4_live_set_sharpness(.6f,0);fsr4_live_set_profile(5);
        check(profile() == 5 && new_look() == 0, "unrelated setter discarded new-look opt-out");
        write(path,"sharpness=0.300\nrcas=1\nprofile=int8-lite-lossy\n");poll();
        check(new_look() == 1, "removing new_look did not restore the default");
        for (const char *bad : {"new_look=\n", "new_look=2\n", "new_look=0junk\n", "new_look=-1\n"}) {
            write(path, bad);
            poll();
            check(new_look() == 1, "malformed new-look preference did not fall back to on");
        }
        const char *gridKeys = "lossy_grid=1\nlossy_grid_div=2.250\nlossy_filter_width=1.600\nlossy_frame_skip=3\n"
                               "lossy_fast_history=0\nlossy_skip_rules=1\n";
        write(path, (std::string("profile=lossy2\nnew_look=1\n") + gridKeys).c_str());
        poll();
        check_grid(1, 2.25f, 1.6f, 3, 0, 1);
        fsr4_live_set_sharpness(.8f, 0);
        fsr4_live_set_profile(5);
        std::ifstream savedGrid(path);
        const std::string contents(std::istreambuf_iterator<char>(savedGrid), {});
        check(contents.find(gridKeys) != std::string::npos, "live setters dropped reduced-grid fields on disk");
        check(contents.find("new_look=1\n") != std::string::npos, "live setters dropped saved new-look");
        check_grid(1, 2.25f, 1.6f, 3, 0, 1);
        for (const char *fixture : {
            "lossy_grid=1junk\nlossy_grid_div=3.0junk\nlossy_filter_width=1.25junk\nlossy_frame_skip=4.0\n"
            "lossy_fast_history=bad\nlossy_skip_rules=bad\n",
            "lossy_grid=2\nlossy_grid_div=5.01\nlossy_filter_width=.99\nlossy_frame_skip=-1\n"
            "lossy_fast_history=2\nlossy_skip_rules=3\n",
            "lossy_grid=-1\nlossy_grid_div=2.24\nlossy_filter_width=1.61\nlossy_frame_skip=5\n",
            "lossy_grid_div=nan\nlossy_filter_width=inf\n", "profile=exact-fast\n"}) {
            write(path, fixture);
            poll();
            check_grid(0, 0, 0, 0, 1, 0);
        }
        write(path, "lossy_grid=0\nlossy_grid_div=5.0\nlossy_filter_width=1.0\nlossy_frame_skip=2\n");
        poll();
        check_grid(0, 5.0f, 1.f, 2);
        unlink(path.c_str());rmdir(temporary);
    } else return 2;
    std::printf("settings %s passed\n",argv[1]);return 0;
} catch(const std::exception &error) {
    std::fprintf(stderr,"settings test: %s\n",error.what());return 1;
}}

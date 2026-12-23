# Set up a game in FSR4Mac

[Download FSR4Mac v5.0](https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/tag/crossover-v5.0) or [build it locally](NATIVE_RUNTIME.md#manager-build).
Move **FSR4Mac** to **Applications**, open it and choose **FSR 4 Full** or
**FSR 4 Lite**. Choose the section below that matches how you play.

## Mac game outside Steam

1. Find the game in FSR4Mac. If it's missing, try **All** or **Add → Add Game…**.
2. Click **Launch** in FSR4Mac each time you play.
3. Select **MetalFX Temporal** in the game's graphics settings.

If **Hardened Runtime** or **Library Validation** blocks launch, click
**Setup** to see what the game requires.

## Mac game on Steam

1. In FSR4Mac, click **Setup** next to the game, then **Copy Launch Option**.
2. In Steam, right-click the game and open **Properties → General**. Save any
   existing launch options, then paste the command into **Launch Options**.
3. Click **Play** in Steam and select **MetalFX Temporal** in the game.

## Windows game on Steam with NotProton

1. Use [NotProton 1.3 or later](https://github.com/NotProtonNot/NotProton/releases).
   In FSR4Mac, click **Setup** next to the game and install or update the plugin if prompted.
2. In Steam, open the game's **Properties → Compatibility**. Scroll **all the way
   to the bottom** and turn on **FSR 4** under **FSR4Mac**.
3. Launch from Steam and select **DLSS Super Resolution** in the game.

Steam can use NotProton as its default tool or as a per-game override.
NotProton also runs Windows-only games when Steam has no tool selected at all.
An explicit choice takes priority. For either default, FSR4Mac looks for a Windows
executable and skips installations with a Mac app or only recognized setup tools.
If a game is missing, show all games and refresh, or select NotProton explicitly
in Steam. You can also install the plugin from the NotProton section of the main
window before any games appear.

If you switched from the Mac version, remove its Steam launch option.

## Windows game in CrossOver

Use CrossOver 24 or later with **D3DMetal**. These steps also apply to
Steam games installed inside the bottle.

1. Close all games and bottles using that copy of CrossOver.
2. In FSR4Mac, click **Install** next to the bottle. If it's missing, use
   **Add → Choose bottle folder…** and select the folder containing `cxbottle.conf`.
3. Launch the game through CrossOver and select **DLSS Super Resolution**.

On CrossOver 26, installation changes the shared D3DMetal framework. To
restore it, click **Remove…** for each configured bottle.

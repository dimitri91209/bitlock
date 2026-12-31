# Installing BitLock (Complete Beginner Guide)

This guide walks you from **zero** — assuming no programming experience, no specific operating system, and no pre-installed tools — to running BitLock on your computer or phone.

**You do NOT need Python, PyTorch, CUDA, ROCm, or Node.js to build or run BitLock.** Everything compiles locally from the files inside this repository.

---

## OS Quick Links

Choose your operating system below. **Linux is first**; once you run the one-line prerequisite command for your Linux distribution, the rest of the Linux steps are identical.

| Operating System | Section | Notes |
| :--- | :--- | :--- |
| **Linux** (Ubuntu, Debian, Linux Mint, Pop!_OS, Arch, Manjaro, EndeavourOS, CachyOS, Fedora, Nobara, RHEL, openSUSE) | [Linux](#linux) | Same build & run steps after one package command |
| **Windows 10 and 11** | [Windows 10 and 11](#windows-10-and-11) | Uses PowerShell + Visual Studio C++ Build Tools |
| **macOS** (Apple Silicon M1–M4 and Intel) | [macOS (Apple Silicon and Intel)](#macos-apple-silicon-and-intel) | Uses Homebrew + MoltenVK (Vulkan on Apple Metal) |
| **Android** (Termux) | [Android (Termux)](#android-termux) | Install Termux from F-Droid (not Play Store) |

After finishing your OS section, everyone follows the exact same next steps:
- [Step A: Download a Model from Hugging Face](#step-a-download-a-model-from-hugging-face)
- [Step B: Find Your GPU Compute Units](#step-b-find-your-gpu-compute-units)
- [Step C: Launch the BitLock Web UI and Chat](#step-c-launch-the-bitlock-web-ui-and-chat)
- [Step D: Quantize and Verify Your First Model](#step-d-quantize-and-verify-your-first-model)
- [Step E: Troubleshooting for Beginners](#step-e-troubleshooting-for-beginners)

---

## Linux

### 1. Open a Terminal
A **terminal** is a text window where you paste commands and press **Enter**.
- Press **`Ctrl + Alt + T`** (works on Ubuntu, Mint, Pop!_OS, and many desktops), **or**
- Open your application menu, search for **Terminal** (or **Konsole** / **Alacritty**), and click it.

### 2. Install Prerequisites (Pick Your Linux Distribution)
Copy and paste **only the command for your distribution**, press **Enter**, and type your computer password when asked (characters will not appear while typing — that is normal).

- **Ubuntu / Debian / Linux Mint / Pop!_OS:**
  ```bash
  sudo apt update && sudo apt install -y git curl build-essential libvulkan1 mesa-vulkan-drivers vulkan-tools
  ```
  *(AMD and Intel GPUs use `mesa-vulkan-drivers` above. If you have an **NVIDIA** GPU, also install your distro's proprietary NVIDIA driver—for example `sudo ubuntu-drivers install` on Ubuntu—which includes NVIDIA's Vulkan driver.)*
- **Arch Linux / Manjaro / EndeavourOS / CachyOS:**
  ```bash
  sudo pacman -S --needed git curl base-devel vulkan-icd-loader vulkan-tools
  ```
  *(Also install your GPU's Vulkan driver if not already installed: `vulkan-radeon` for AMD, `nvidia-utils` for NVIDIA, or `vulkan-intel` for Intel.)*
- **Fedora / Nobara / RHEL:**
  ```bash
  sudo dnf install -y git curl gcc gcc-c++ make vulkan-loader vulkan-tools mesa-vulkan-drivers
  ```
  *(NVIDIA GPU users: install the proprietary NVIDIA driver from RPM Fusion, which provides Vulkan support.)*
- **openSUSE Tumbleweed / Leap:**
  ```bash
  sudo zypper install -y git curl gcc gcc-c++ make libvulkan1 vulkan-tools
  ```
  *(Install `Mesa-vulkan-device-select` / Mesa Vulkan drivers for AMD/Intel, or the NVIDIA proprietary driver for NVIDIA.)*

> **Note:** After this single package command finishes, **all remaining Linux steps below are identical** across every Linux distribution.

### 3. Install Rust (the Language BitLock Is Written In)
Paste this command and press **Enter**:
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```
When it asks for installation options, press **Enter** (default option `1`). Then load Rust into your current terminal:
```bash
source "$HOME/.cargo/env"
```

### 4. Download and Build BitLock
```bash
git clone https://github.com/dimitri91209/bitlock.git
cd bitlock
cargo build --manifest-path engine/Cargo.toml --release --offline
```
- **Why `--offline`?** All Rust libraries BitLock needs are already included in `engine/vendor/`, so compilation does not need to download anything from the internet.
- The first build takes a few minutes depending on your CPU. When it finishes, you will see `Finished 'release' profile`.

### 5. Verify Your Build
```bash
./engine/target/release/bitlock --help
./engine/target/release/bitlock gpu-verify --backend vulkan
```
If both print output without errors (and `gpu-verify` reports your GPU), BitLock is installed! Continue to [Step A: Download a Model from Hugging Face](#step-a-download-a-model-from-hugging-face).

---

## Windows 10 and 11

### 1. Open PowerShell
1. Click the **Start** button (Windows logo).
2. Type **`PowerShell`**.
3. Click **Windows PowerShell**.

### 2. Install Prerequisites
You need **Git**, a **C++ linker**, **GPU Vulkan drivers**, and **Rust**. You can install them using the official installers (recommended for beginners):

1. **Git for Windows:** Download and run the installer from `https://git-scm.com/download/win`. Click **Next** through the defaults.
2. **Visual Studio C++ Build Tools:** Download from `https://visualstudio.microsoft.com/visual-cpp-build-tools/`. Run it, check **"Desktop development with C++"**, and click **Install**.
3. **GPU Drivers (includes Vulkan):** Update your graphics driver from your GPU maker:
   - **AMD:** AMD Software: Adrenalin Edition (`https://www.amd.com/en/support`)
   - **NVIDIA:** GeForce / Studio Driver (`https://www.nvidia.com/drivers`)
   - **Intel:** Intel Arc & Iris Xe Graphics Driver (`https://www.intel.com/content/www/us/en/download-center/home.html`)
4. **Rust:** Download and run `rustup-init.exe` from `https://rustup.rs/`. Press **Enter** to accept the default installation.

**Close PowerShell and open a brand-new PowerShell window** so Windows picks up Git and Rust.

### 3. Download and Build BitLock
```powershell
git clone https://github.com/dimitri91209/bitlock.git
cd bitlock
cargo build --manifest-path engine\Cargo.toml --release --offline
```
All Rust libraries are pre-vendored in `engine/vendor/`, so no internet access is required during compilation.

### 4. Verify Your Build
```powershell
.\engine\target\release\bitlock.exe --help
.\engine\target\release\bitlock.exe gpu-verify --backend vulkan
```
Once both succeed, continue to [Step A: Download a Model from Hugging Face](#step-a-download-a-model-from-hugging-face).

---

## macOS (Apple Silicon and Intel)

macOS does not include Vulkan natively, so you will install **MoltenVK**, which translates Vulkan commands onto Apple's **Metal** graphics API.

### 1. Open Terminal
Press **`Command (⌘) + Space`**, type **`Terminal`**, and press **Enter**.

### 2. Install Xcode Command Line Tools
```bash
xcode-select --install
```
Click **Install** in the popup window and wait for it to finish.

### 3. Install Homebrew, Git, and MoltenVK (Vulkan on Metal)
If you do not already have Homebrew, install it from `https://brew.sh/`:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```
*(Follow the 2 lines Homebrew prints at the end to add `brew` to your PATH.)*

Then install Git, Vulkan loader, MoltenVK, and Vulkan tools:
```bash
brew install git molten-vk vulkan-loader vulkan-tools
```

### 4. Install Rust
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```
Press **Enter** for default option `1`, then run:
```bash
source "$HOME/.cargo/env"
```

### 5. Download and Build BitLock
```bash
git clone https://github.com/dimitri91209/bitlock.git
cd bitlock
cargo build --manifest-path engine/Cargo.toml --release --offline
```

### 6. Verify Your Build
```bash
./engine/target/release/bitlock --help
./engine/target/release/bitlock gpu-verify --backend vulkan
```
Once both succeed, continue to [Step A: Download a Model from Hugging Face](#step-a-download-a-model-from-hugging-face).

---

## Android (Termux)

### 1. Install Termux
Download and install **Termux** from **F-Droid** (`https://f-droid.org/packages/com.termux/`). Do **not** use the outdated Google Play Store version.

### 2. Install Prerequisites
Open Termux and run:
```bash
pkg update && pkg upgrade -y
pkg install -y git rust clang vulkan-loader-android
```

### 3. Download and Build BitLock
```bash
git clone https://github.com/dimitri91209/bitlock.git
cd bitlock
cargo build --manifest-path engine/Cargo.toml --release --offline
```

### 4. Verify Your Build
```bash
./engine/target/release/bitlock --help
./engine/target/release/bitlock gpu-verify --backend vulkan
```
*(If Android's Vulkan loader is missing on your device, check your phone's driver support in [Step E: Troubleshooting for Beginners](#step-e-troubleshooting-for-beginners).)*

---

## Step A: Download a Model from Hugging Face

BitLock runs standard Hugging Face **`.safetensors`** model folders. Create a `models` folder inside your `bitlock` folder and place your downloaded model inside it.

Good starter models:
- **Small / fast test (~2.2 GB):** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Stronger general chat (~16.4 GB):** `Qwen/Qwen3-8B`

### Option 1: Using the Web Browser (No Extra Tools)
1. Open `https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/main` in your browser.
2. Create a folder named `models/TinyLlama-1.1B-Chat-v1.0` inside your `bitlock` folder.
3. Download all `.safetensors`, `.json`, and tokenizer files into that folder.

### Option 2: Using `git` with `git-lfs`
First install `git-lfs` if you do not have it yet (`sudo apt install -y git-lfs` on Ubuntu/Debian, `sudo pacman -S git-lfs` on Arch, `sudo dnf install -y git-lfs` on Fedora, `brew install git-lfs` on macOS; already included with Git for Windows), then run:
```bash
mkdir -p models
git lfs install
git clone https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0 models/TinyLlama-1.1B-Chat-v1.0
```

### Option 3: Using the Hugging Face CLI (if installed)
```bash
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir ./models/TinyLlama-1.1B-Chat-v1.0
```

---

## Step B: Find Your GPU Compute Units

**Why does BitLock ask for this?** Vulkan does not have a standard way to ask your graphics card how many **Compute Units** it has (AMD calls them **CU**, NVIDIA calls them **SM**, Intel calls them **Xe-Core**). If you do not specify it, BitLock estimates **`64`** for a dedicated GPU or **`16`** for an integrated GPU.

Look up your GPU's number (search `"<your GPU name> compute units"` or `"<your GPU name> SM count"`). Not sure which GPU you have? Run `vulkaninfo --summary` on Linux/macOS, or open **Task Manager → Performance → GPU** on Windows. Quick reference examples:

| GPU Example | `--compute-units` Value |
| :--- | :---: |
| AMD Radeon AI PRO R9700 / RX 9070 XT | `64` |
| AMD Radeon RX 7900 XTX | `96` |
| AMD Radeon RX 7800 XT | `60` |
| AMD Radeon RX 6600 | `28` |
| NVIDIA GeForce RTX 4090 | `128` |
| NVIDIA GeForce RTX 4080 | `76` |
| NVIDIA GeForce RTX 3060 | `28` |
| Intel Arc A770 | `32` |
| Intel Arc A750 | `28` |
| Apple Silicon (M1 / M2 / M3 / M4 base) | `8`–`10` *(Pro/Max: `16`–`40`)* |

You can pass `--compute-units <N>` on the command line **or change it live later inside the Web UI Settings drawer** without unloading your model.

---

## Step C: Launch the BitLock Web UI and Chat

From inside the `bitlock` folder, replace `64` with your GPU's number from Step B:

**Linux, macOS, and Android (Termux):**
```bash
./engine/target/release/bitlock --serve --models-dir ./models --compute-units 64 --port 8096 --open
```

**Windows (PowerShell):**
```powershell
.\engine\target\release\bitlock.exe --serve --models-dir .\models --compute-units 64 --port 8096 --open
```

Your default web browser will open automatically to `http://127.0.0.1:8096`. Click your model, click **Load**, and start chatting!

### Optional: Desktop Launcher Window (`launch_bitlock.py`)
If you already have **Python 3** installed and prefer a simple Start/Stop button window:
```bash
python3 launch_bitlock.py --models-dir ./models --compute-units 64
```
*(Python 3 is **only** needed for this optional launcher window — `bitlock` itself requires zero Python.)*

---

## Step D: Quantize and Verify Your First Model

BitLock can compress a `.safetensors` model **without losing a single weight bit** (data-free, exact round-trip). You can do this either from the **Quantize** screen in the Web UI or from the terminal:

**Linux, macOS, and Android (Termux):**
```bash
# 1. Compress the model (safe automatic RAM limit)
./engine/target/release/bitlock quantize-model \
  --input ./models/TinyLlama-1.1B-Chat-v1.0 \
  --output ./models/TinyLlama-1.1B-Chat-v1.0-bitlock \
  --max-memory auto

# 2. Verify every single weight bit matches the original exactly
./engine/target/release/bitlock verify \
  --input ./models/TinyLlama-1.1B-Chat-v1.0-bitlock \
  --original ./models/TinyLlama-1.1B-Chat-v1.0 \
  --with-inspect
```

**Windows (PowerShell):**
```powershell
.\engine\target\release\bitlock.exe quantize-model `
  --input .\models\TinyLlama-1.1B-Chat-v1.0 `
  --output .\models\TinyLlama-1.1B-Chat-v1.0-bitlock `
  --max-memory auto

.\engine\target\release\bitlock.exe verify `
  --input .\models\TinyLlama-1.1B-Chat-v1.0-bitlock `
  --original .\models\TinyLlama-1.1B-Chat-v1.0 `
  --with-inspect
```

Look for `"outcome_lossless_match": true` in the verify output. Once verified, you can load the `-bitlock` folder in the Web UI just like the original model!

---

## Step E: Troubleshooting for Beginners

### "`cargo` is not recognized" / "`cargo: command not found`"
- **Linux / macOS:** Run `source "$HOME/.cargo/env"`, or close and reopen your terminal.
- **Windows:** Close PowerShell and open a new PowerShell window after installing `rustup-init.exe`.

### "linker `cc` not found" or "`link.exe` not found"
- **Linux:** Install the C compiler from your distribution's command in [Linux](#linux) (`build-essential` on Ubuntu/Debian, `base-devel` on Arch, `gcc gcc-c++ make` on Fedora/openSUSE).
- **Windows:** Install **Visual Studio C++ Build Tools** with the **"Desktop development with C++"** workload checked, then reopen PowerShell.
- **macOS:** Run `xcode-select --install`.

### "Vulkan library not found" or no GPU detected
- Check whether your system sees a Vulkan GPU by running `vulkaninfo --summary` (Linux/macOS/Windows with Vulkan SDK).
- **Linux:** Make sure `mesa-vulkan-drivers` (AMD/Intel) or `nvidia-utils` (NVIDIA) is installed alongside `libvulkan1`/`vulkan-loader`.
- **Windows:** Update your AMD, NVIDIA, or Intel graphics driver.
- **macOS:** Make sure `brew install molten-vk vulkan-loader` completed without errors.

### Out of memory while quantizing
Pass a smaller memory cap with `--max-memory` (for example, `--max-memory 8G` or `--max-memory 16G`). BitLock automatically reduces CPU worker threads to stay within that limit while producing byte-identical output.

### Opening the Web UI from your phone on the same Wi-Fi
Add `--lan` to the server command:
```bash
./engine/target/release/bitlock --serve --models-dir ./models --compute-units 64 --lan --port 8096
```
BitLock will print a URL such as `http://192.168.1.42:8096` that you can open on your phone's browser. You can also toggle LAN access and set a server password live inside the Web UI Settings drawer.

---

For all CLI flags, `bitlock.yaml` options, and environment variables, see [docs/CLI_AND_SERVING.md](docs/CLI_AND_SERVING.md). For a visual tour of the Web UI, see [docs/WEB_UI.md](docs/WEB_UI.md).

## Community Benchmarks (Optional)

Want to test your GPU and share a reproducible report? If you have **Python 3** installed, you can run the zero-dependency community benchmark script (Python 3 standard library only, `0` `pip install`, automatic HuggingFace downloads, automatic cleanup of temporary quantized files):

**Linux, macOS, and Android (Termux):**
```bash
python3 scripts/community_benchmark.py --preset quick --compute-units <N>
```

**Windows (PowerShell):**
```powershell
py -3 scripts\community_benchmark.py --preset quick --compute-units <N>
```

Replace `<N>` with your GPU's compute unit count from [Step B: Find Your GPU Compute Units](#step-b-find-your-gpu-compute-units) (or omit `--compute-units` to use `auto`). When the run finishes, paste the printed Markdown report directly into a GitHub Issue. For all presets (`quick`, `standard`, `full`) and CLI flags, see [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-community-benchmarks-zero-dependency-any-vulkan-13-gpu).

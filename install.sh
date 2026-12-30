#!/usr/bin/env bash
# Idempotent installer for double-tap-Ctrl Whisper dictation.
# Run as the desktop user (it will sudo only for the two root-owned bits).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HOME/.local/share/dictate"

if [[ "${1:-}" == "--uninstall" ]]; then
  echo ">>> speakwrite: uninstalling"
  systemctl --user disable --now dictate.service ydotoold.service 2>/dev/null || true
  rm -f "$HOME/.config/systemd/user/dictate.service"         "$HOME/.config/systemd/user/ydotoold.service"
  systemctl --user daemon-reload
  rm -rf "$DEST"
  sudo rm -f /usr/local/bin/dictate-toggle              /etc/udev/rules.d/99-uinput-dictate.rules              /etc/udev/rules.d/99-dictate-input.rules
  sudo udevadm control --reload || true
  cat <<'MSG'
>>> removed. Two things are left for you (they're shared config):
    1. Delete the speakwrite lines from /etc/keyd/default.conf
       ([global] oneshot_timeout, the leftcontrol overload in [main],
       and the [dtap] section), then: sudo keyd reload
    2. Downloaded models remain in ~/.cache/huggingface — delete if unwanted.
MSG
  exit 0
fi

# Both environments run on a Python that uv owns, never on Fedora's: a Fedora release
# upgrade replaces the system Python and kills every environment built on it.
make_env() { # make_env <dir> <python version>: keeps an env that already runs on uv's Python
  local real; real="$(readlink -f "$1/bin/python" 2>/dev/null || true)"
  if [[ -x "$real" && "$real" != /usr/* ]]; then return; fi
  uv venv --clear --managed-python --python "$2" "$1"
}
command -v uv >/dev/null || sudo dnf install -y uv

echo ">>> dictation: python env + faster-whisper"
mkdir -p "$DEST"
# evdev (Esc-cancel) is compiled on install, so it needs a C compiler and kernel headers
rpm -q gcc kernel-headers >/dev/null 2>&1 || sudo dnf install -y gcc kernel-headers
make_env "$DEST/venv" 3.14
uv pip install -q --upgrade --python "$DEST/venv/bin/python" faster-whisper evdev

echo ">>> dictation: daemon + toggle script"
install -m 0755 "$HERE/dictated.py" "$DEST/dictated.py"
# keyd runs the toggle as root, so it lives in a root-owned path.
sudo install -m 0755 "$HERE/dictate-toggle" /usr/local/bin/dictate-toggle

echo ">>> dictation: /dev/uinput access for ydotoold (user-level)"
sudo tee /etc/udev/rules.d/99-uinput-dictate.rules >/dev/null <<'EOF'
KERNEL=="uinput", GROUP="input", MODE="0660", TAG+="uaccess"
EOF
sudo udevadm control --reload && sudo udevadm trigger /dev/uinput || true

echo ">>> dictation: Esc-cancel needs read access to keyd's virtual keyboard"
sudo tee /etc/udev/rules.d/99-dictate-input.rules >/dev/null <<'EOF'
KERNEL=="event*", ATTRS{name}=="keyd virtual keyboard", TAG+="uaccess"
EOF
sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=input || true

echo ">>> dictation: Nemotron streaming engine (own Python 3.12 env, which NeMo"
echo "    needs; this install is several GB)"
make_env "$DEST/nemo-venv" 3.12
# numba floor: without it uv picks a 2021 numba that cannot build on 3.12.
# torch pin: NeMo 3.0 does not load on torch 2.16 (torch.jit.script is gone).
uv pip install -q --python "$DEST/nemo-venv/bin/python" "nemo_toolkit[asr]" "numba>=0.60" "torch==2.13.0"
install -m 0755 "$HERE/nemotron_stream.py" "$DEST/nemotron_stream.py"

echo ">>> dictation: systemd user services"
mkdir -p "$HOME/.config/systemd/user"
install -m 0644 "$HERE/systemd/ydotoold.service" "$HOME/.config/systemd/user/"
install -m 0644 "$HERE/systemd/dictate.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now ydotoold.service dictate.service

cat <<'EOF'
>>> dictation installed.
    Trigger: requires the keyd snippet — see keyd/speakwrite.conf in this
    repo for the 4 lines to merge into /etc/keyd/default.conf.
    First start downloads the Whisper model (~3 GB for large-v3); watch:
        journalctl --user -fu dictate
EOF

#!/bin/bash
# 编译并打包 Voice Dictate.app，生成应用图标并安装到 ~/Applications/Voice Dictate.app
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

APP="Voice Dictate.app"
TARGET_APP="$HOME/Applications/$APP"
MC="$(pwd)/.mcache"
mkdir -p "$MC" "$HOME/Applications"

VOICE_ASR_HOST="${VOICE_ASR_HOST:-127.0.0.1}"
VOICE_ASR_PORT="${VOICE_ASR_PORT:-8765}"
VOICE_ASR_BUNDLE_ID="${VOICE_ASR_BUNDLE_ID:-com.voice-asr.dictate}"
VOICE_ASR_LAUNCH_AGENT="${VOICE_ASR_LAUNCH_AGENT:-com.voice-asr.server}"

echo "== 生成应用图标 =="
ICONSET="$(pwd)/AppIcon.iconset"
rm -rf "$ICONSET" AppIcon.icns
mkdir -p "$ICONSET"
swift -module-cache-path "$MC" - "$ICONSET" <<'SWIFT'
import AppKit

let dir = CommandLine.arguments[1]

func renderIcon(size: Int, filename: String) {
    let s = CGFloat(size)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: size,
        pixelsHigh: size,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    rep.size = NSSize(width: s, height: s)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

    let pad = s * 0.08
    let box = NSRect(x: pad, y: pad, width: s - pad * 2, height: s - pad * 2)
    let bg = NSBezierPath(roundedRect: box, xRadius: box.width * 0.24, yRadius: box.height * 0.24)
    let grad = NSGradient(
        starting: NSColor(srgbRed: 0.09, green: 0.84, blue: 0.55, alpha: 1.0),
        ending: NSColor(srgbRed: 0.04, green: 0.67, blue: 0.42, alpha: 1.0)
    )!
    grad.draw(in: bg, angle: -90)

    NSColor.white.setFill()
    NSColor.white.setStroke()
    let u = s / 100.0
    let cx = s * 0.5
    let cy = s * 0.5

    let head = NSRect(x: cx - 10 * u, y: cy - 3 * u, width: 20 * u, height: 32 * u)
    NSBezierPath(roundedRect: head, xRadius: 10 * u, yRadius: 10 * u).fill()

    let cradle = NSBezierPath()
    cradle.lineWidth = 4.6 * u
    cradle.lineCapStyle = .round
    cradle.appendArc(withCenter: NSPoint(x: cx, y: cy + 7 * u), radius: 17 * u, startAngle: 185, endAngle: 355, clockwise: false)
    cradle.stroke()

    let stem = NSBezierPath()
    stem.lineWidth = 4.6 * u
    stem.lineCapStyle = .round
    stem.move(to: NSPoint(x: cx, y: cy - 10 * u))
    stem.line(to: NSPoint(x: cx, y: cy - 20 * u))
    stem.move(to: NSPoint(x: cx - 9 * u, y: cy - 20 * u))
    stem.line(to: NSPoint(x: cx + 9 * u, y: cy - 20 * u))
    stem.stroke()

    NSGraphicsContext.restoreGraphicsState()
    let data = rep.representation(using: .png, properties: [:])!
    try! data.write(to: URL(fileURLWithPath: "\(dir)/\(filename)"))
}

for (sz, name) in [
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
    (1024, "icon_512x512@2x.png"),
] {
    renderIcon(size: sz, filename: name)
}
SWIFT

HAS_ICON=0
if command -v iconutil >/dev/null 2>&1 && iconutil -c icns "$ICONSET" -o AppIcon.icns; then
  HAS_ICON=1
fi
rm -rf "$ICONSET"

echo "== 编译 VoiceDictate.swift (target arm64-apple-macos14.0) =="
swiftc -O -target arm64-apple-macos14.0 -module-cache-path "$MC" \
  -framework SwiftUI -framework AppKit -framework AVFoundation -framework WebKit -framework QuartzCore -framework ApplicationServices \
  VoiceDictate.swift -o VoiceDictate

echo "== 打包到 $TARGET_APP =="
rm -rf "$APP" "$TARGET_APP"
mkdir -p "$TARGET_APP/Contents/MacOS" "$TARGET_APP/Contents/Resources"
mv VoiceDictate "$TARGET_APP/Contents/MacOS/VoiceDictate"
if [ "$HAS_ICON" -eq 1 ]; then
  mv AppIcon.icns "$TARGET_APP/Contents/Resources/AppIcon.icns"
  ICON_PLIST=$'    <key>CFBundleIconFile</key>\n    <string>AppIcon</string>'
else
  ICON_PLIST=""
fi

cat > "$TARGET_APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Voice Dictate</string>
    <key>CFBundleDisplayName</key>
    <string>Voice Dictate</string>
    <key>CFBundleIdentifier</key>
    <string>$VOICE_ASR_BUNDLE_ID</string>
    <key>CFBundleVersion</key>
    <string>1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>VoiceDictate</string>
$ICON_PLIST
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Voice Dictate 需要麦克风录制你的语音，音频仅发送到本机 voice-asr 服务进行离线识别。</string>
    <key>VoiceAsrHost</key>
    <string>$VOICE_ASR_HOST</string>
    <key>VoiceAsrPort</key>
    <string>$VOICE_ASR_PORT</string>
    <key>VoiceAsrRoot</key>
    <string>$ROOT</string>
    <key>VoiceAsrLaunchAgent</key>
    <string>$VOICE_ASR_LAUNCH_AGENT</string>
</dict>
</plist>
PLIST

SIGN_ID="${VOICE_ASR_CODESIGN_ID:-Voice Dictate Local Dev}"
if security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"$SIGN_ID\""; then
  echo "== 使用固定本地证书签名 ($SIGN_ID) =="
  codesign --force --deep --sign "$SIGN_ID" "$TARGET_APP"
else
  echo "== 未检测到固定本地证书，回退为 Ad-hoc 签名（建议运行 ./macos/setup-codesign.sh 避免重编后重授权） =="
  codesign --force --deep --sign - "$TARGET_APP"
fi

vtool -show "$TARGET_APP/Contents/MacOS/VoiceDictate" | grep -E 'platform|minos|sdk' || true
ls -l "$TARGET_APP/Contents/MacOS/VoiceDictate"
codesign -dv "$TARGET_APP" 2>&1 | sed -n '1,4p'
codesign -dr - "$TARGET_APP" 2>&1 || true

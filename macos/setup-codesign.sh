#!/bin/bash
# 为本机配置固定的本地代码签名证书（"Voice Dictate Local Dev"）。
# 有了固定证书后，macOS 会按“证书 + Bundle ID”记住辅助功能/输入监控/麦克风权限，
# 以后修改代码重新编译 Voice Dictate.app，无需再次去系统设置重新开启权限！
set -euo pipefail

CERT_NAME="${VOICE_ASR_CODESIGN_ID:-Voice Dictate Local Dev}"
KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"

if security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"$CERT_NAME\""; then
  echo "✓ 本地代码签名证书已存在: $CERT_NAME"
  security find-identity -v -p codesigning | grep -F "\"$CERT_NAME\""
  exit 0
fi

TMP="$(mktemp -d)"
chmod 700 "$TMP"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/openssl.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = v3_codesign
prompt = no

[dn]
CN = $CERT_NAME

[v3_codesign]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always,issuer
EOF

echo "== 1. 生成 10 年期本地代码签名证书 ($CERT_NAME) =="
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout "$TMP/key.pem" -out "$TMP/cert.pem" \
  -days 3650 -config "$TMP/openssl.cnf" 2>/dev/null

PASS="$(openssl rand -hex 16)"
openssl pkcs12 -export \
  -out "$TMP/cert.p12" \
  -inkey "$TMP/key.pem" \
  -in "$TMP/cert.pem" \
  -passout "pass:$PASS"

echo "== 2. 导入登录钥匙串（允许 codesign 免弹窗使用）=="
security import "$TMP/cert.p12" -k "$KEYCHAIN" -P "$PASS" -T /usr/bin/codesign -T /usr/bin/security

echo "== 3. 信任该证书用于代码签名（如弹出系统密码/Touch ID，请允许一次）=="
security add-trusted-cert -r trustRoot -p codeSign -k "$KEYCHAIN" "$TMP/cert.pem"

echo "== 验证 =="
security find-identity -v -p codesigning | grep -F "\"$CERT_NAME\""

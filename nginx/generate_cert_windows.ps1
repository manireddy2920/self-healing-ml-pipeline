# generate_cert_windows.ps1
# Generates a self-signed TLS certificate for Watchman local development.
# Works on Windows without requiring a manual OpenSSL installation.
#
# Usage (from the shlp/ root):
#   powershell -ExecutionPolicy Bypass -File nginx\generate_cert_windows.ps1
#
# After running, docker-compose up will find the certs at nginx/certs/.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$certsDir = Join-Path $PSScriptRoot "certs"
New-Item -ItemType Directory -Force -Path $certsDir | Out-Null

$crtPath = Join-Path $certsDir "watchman.crt"
$keyPath = Join-Path $certsDir "watchman.key"

# ── Try Git's bundled OpenSSL first ──────────────────────────────────────────
$gitOpenssl = "C:\Program Files\Git\usr\bin\openssl.exe"
$opensslExe = $null

if (Test-Path $gitOpenssl) {
    $opensslExe = $gitOpenssl
    Write-Host "Using Git's bundled OpenSSL: $opensslExe"
} else {
    # Look for any openssl.exe on PATH
    $found = Get-Command openssl.exe -ErrorAction SilentlyContinue
    if ($found) {
        $opensslExe = $found.Source
        Write-Host "Using OpenSSL from PATH: $opensslExe"
    }
}

if ($opensslExe) {
    # ── OpenSSL path ──────────────────────────────────────────────────────────
    # Create a temporary config file for the Subject Alternative Name
    $tmpConf = [System.IO.Path]::GetTempFileName() + ".cnf"
    @"
[req]
default_bits       = 2048
prompt             = no
default_md         = sha256
distinguished_name = dn
x509_extensions    = v3_req

[dn]
C  = IN
ST = Telangana
L  = Hyderabad
O  = Watchman
CN = watchman.local

[v3_req]
subjectAltName = @alt_names

[alt_names]
DNS.1 = watchman.local
DNS.2 = api.watchman.local
DNS.3 = localhost
IP.1  = 127.0.0.1
"@ | Set-Content $tmpConf

    & $opensslExe req -x509 -nodes -days 365 -newkey rsa:2048 `
        -keyout $keyPath `
        -out    $crtPath `
        -config $tmpConf

    Remove-Item $tmpConf -Force

} else {
    # ── PowerShell fallback: New-SelfSignedCertificate + export ───────────────
    Write-Host "OpenSSL not found. Falling back to PowerShell New-SelfSignedCertificate..."

    $cert = New-SelfSignedCertificate `
        -DnsName "watchman.local", "api.watchman.local", "localhost" `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -NotAfter (Get-Date).AddDays(365) `
        -KeyAlgorithm RSA `
        -KeyLength 2048 `
        -HashAlgorithm SHA256 `
        -KeyExportPolicy Exportable

    # Export the certificate (public part) as PEM
    $certBytes = $cert.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Cert)
    $b64 = [Convert]::ToBase64String($certBytes, [Base64FormattingOptions]::InsertLineBreaks)
    "-----BEGIN CERTIFICATE-----`n$b64`n-----END CERTIFICATE-----" | Set-Content $crtPath

    # Export the private key as PEM (requires the cert to be in My store)
    $pfxBytes = $cert.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Pfx, "")
    $pfxPath  = Join-Path $certsDir "watchman_tmp.pfx"
    [IO.File]::WriteAllBytes($pfxPath, $pfxBytes)

    # Convert PFX → PEM key via certutil (always present on Windows)
    # certutil doesn't output PKCS#8 PEM natively, so we use openssl if present;
    # otherwise write a helper note.
    $gitOpenssl2 = "C:\Program Files\Git\usr\bin\openssl.exe"
    if (Test-Path $gitOpenssl2) {
        & $gitOpenssl2 pkcs12 -in $pfxPath -nocerts -nodes -out $keyPath -passin pass: 2>$null
        Remove-Item $pfxPath -Force
    } else {
        Write-Warning @"
Could not export the private key to PEM format automatically.
Install Git for Windows (https://git-scm.com) which bundles OpenSSL, then re-run this script.
Alternatively, install OpenSSL for Windows: https://slproweb.com/products/Win32OpenSSL.html
The PFX file has been saved to: $pfxPath
"@
        # Clean up cert from store
        Remove-Item "Cert:\CurrentUser\My\$($cert.Thumbprint)" -Force
        exit 1
    }

    # Remove the temp cert from the Windows store
    Remove-Item "Cert:\CurrentUser\My\$($cert.Thumbprint)" -Force
}

# ── Verify ────────────────────────────────────────────────────────────────────
if ((Test-Path $crtPath) -and (Test-Path $keyPath)) {
    Write-Host ""
    Write-Host "Self-signed certificate generated successfully:" -ForegroundColor Green
    Write-Host "   $crtPath"
    Write-Host "   $keyPath"
    Write-Host ""
    Write-Host "Add these lines to C:\Windows\System32\drivers\etc\hosts (run as Administrator):"
    Write-Host "   127.0.0.1  watchman.local"
    Write-Host "   127.0.0.1  api.watchman.local"
    Write-Host ""
    Write-Host "Then run:  docker-compose up --build"
} else {
    Write-Error "Certificate generation failed. Check the output above for errors."
    exit 1
}

@echo off
setlocal
rem Launch free-pi-cli through the local billion-context (bili) compression proxy
rem via bili's cert-MITM lane. free-pi's base URL stays official (its stored
rem sign-in is pinned to that issuer); TLS is intercepted instead.
rem Nothing inside %USERPROFILE%\.free-pi is modified.
rem
rem free-pi is started through node directly: the npm .cmd shim does not
rem reliably carry the proxy env into the TUI process on Windows.

set "PROXY_ORIGIN=http://127.0.0.1:8787"
set "CA_FILE=%USERPROFILE%\.local\share\billion-context\ca\root-ca.pem"
set "FP_ENTRY=%APPDATA%\npm\node_modules\free-pi-cli\dist\index.js"
set "HTTPS_PROXY=%PROXY_ORIGIN%"
set "HTTP_PROXY=%PROXY_ORIGIN%"
set "NODE_USE_ENV_PROXY=1"
set "NODE_EXTRA_CA_CERTS=%CA_FILE%"
set "NO_PROXY=127.0.0.1,localhost,::1"
set "FREEPI_NO_AUTO_UPDATE=1"

echo [bili] HTTPS_PROXY=%HTTPS_PROXY% NODE_USE_ENV_PROXY=%NODE_USE_ENV_PROXY%
echo [bili] NODE_EXTRA_CA_CERTS=%NODE_EXTRA_CA_CERTS%
if not exist "%CA_FILE%" echo [bili] WARNING: bili root CA missing at %CA_FILE%

curl -s -o nul --max-time 3 "%PROXY_ORIGIN%/__bili/health"
if not errorlevel 1 goto haveproxy
echo [bili] proxy not running, starting it...
start "bili" /min cmd /c "bili start"
goto waitproxy

:waitproxy
ping -n 2 127.0.0.1 >nul
curl -s -o nul --max-time 2 "%PROXY_ORIGIN%/__bili/health"
if errorlevel 1 goto waitproxy

:haveproxy
if not exist "%FP_ENTRY%" goto use_npx
node "%FP_ENTRY%" %*
exit /b %errorlevel%

:use_npx
npx -y free-pi-cli@latest %*
exit /b %errorlevel%

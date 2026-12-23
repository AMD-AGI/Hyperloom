# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
param([string]$Trace = "", [string]$Probe = "explore")
# Load a Chrome trace into chrome://tracing's own importer (Catapult) in headless
# Chrome, through the DevTools protocol, and report what it imported.
$ErrorActionPreference = 'Stop'
$chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$ud = Join-Path $env:TEMP "ruppell-cdp-profile"
$port = 9333
$p = Start-Process $chrome -PassThru -ArgumentList "--headless=new", "--remote-debugging-port=$port", "--user-data-dir=$ud", "--no-first-run", "--no-default-browser-check", "about:blank"
try {
  $ws = $null
  for ($i = 0; $i -lt 30 -and -not $ws; $i++) {
    Start-Sleep -Milliseconds 500
    try { $tabs = (New-Object Net.WebClient).DownloadString("http://127.0.0.1:$port/json") | ConvertFrom-Json; $ws = ($tabs | Where-Object { $_.type -eq "page" } | Select-Object -First 1).webSocketDebuggerUrl } catch {}
  }
  if (-not $ws) { throw "no page tab" }
  $client = New-Object System.Net.WebSockets.ClientWebSocket
  $ct = [Threading.CancellationToken]::None
  $client.ConnectAsync([Uri]$ws, $ct).Wait()
  $script:msgId = 0
  function Call($method, $params) {
    $script:msgId++
    $json = @{ id = $script:msgId; method = $method; params = $params } | ConvertTo-Json -Depth 5 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    $client.SendAsync((New-Object ArraySegment[byte] -ArgumentList (, $bytes)), 'Text', $true, $ct).Wait()
    while ($true) {
      $buf = New-Object byte[] 1048576; $ms = New-Object IO.MemoryStream
      do { $r = $client.ReceiveAsync((New-Object ArraySegment[byte] -ArgumentList (, $buf)), $ct).Result; $ms.Write($buf, 0, $r.Count) } until ($r.EndOfMessage)
      $msg = [Text.Encoding]::UTF8.GetString($ms.ToArray()) | ConvertFrom-Json
      if ($msg.id -eq $script:msgId) { return $msg }
    }
  }
  function Eval($expr) {
    $r = Call "Runtime.evaluate" @{ expression = $expr; returnByValue = $true; awaitPromise = $true }
    if ($r.result.exceptionDetails) { return ($r.result.exceptionDetails | ConvertTo-Json -Depth 6 -Compress) }
    return $r.result.result.value
  }

  # chrome://tracing is an internal debugging page, off by default: switch it on
  # in this throwaway profile from chrome://chrome-urls.
  $null = Call "Page.navigate" @{ url = "chrome://chrome-urls" }
  Start-Sleep -Seconds 3
  $clickJs = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "cdp_enable_debug.js"))
  "chrome-urls: " + (Eval $clickJs)
  Start-Sleep -Seconds 1
  $null = Call "Page.navigate" @{ url = "chrome://tracing" }
  Start-Sleep -Seconds 4

  if ($Probe -eq "explore") {
    Eval "JSON.stringify({href: location.href, title: document.title, tr: typeof tr, importer: (typeof tr !== 'undefined' && tr.importer) ? Object.keys(tr.importer) : null})"
  } else {
    # Send the trace in chunks: one DevTools message cannot carry a serving-size
    # trace (146 MB failed); the page joins them before importing.
    $data = [IO.File]::ReadAllText($Trace)
    $chunk = 8MB
    $null = Eval "window.__t = []; 0"
    for ($o = 0; $o -lt $data.Length; $o += $chunk) {
      $lit = ConvertTo-Json -Compress -InputObject $data.Substring($o, [Math]::Min($chunk, $data.Length - $o))
      $null = Eval "window.__t.push($lit); 0"
    }
    $importJs = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "cdp_import.js")).Replace("__TRACE__", "window.__t.join('')")
    Eval $importJs
  }
} finally {
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
}

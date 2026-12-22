# Prints how loud a program plays sound, from the Windows audio meters (no recording, nothing installed).
#   powershell -File tools/audio_peak.ps1 [-Process CivilizationVI] [-Seconds 5]
# One line: the highest and the average peak level (0..1) of that program's audio sessions over the time,
# sampled every 50 ms. 0 means silence.
param([string]$Process = "CivilizationVI", [double]$Seconds = 5)

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Collections.Generic;

[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator { int NotImpl1(); int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice device); }
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice { int Activate(ref Guid iid, int ctx, IntPtr p, [MarshalAs(UnmanagedType.IUnknown)] out object o); }
[Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionManager2 { int NotImpl1(); int NotImpl2(); int GetSessionEnumerator(out IAudioSessionEnumerator e); }
[Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionEnumerator { int GetCount(out int n); int GetSession(int i, out IAudioSessionControl2 s); }
[Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionControl2 {
  int a(); int b(); int c(); int d(); int e(); int f(); int g(); int h(); int i();
  int GetSessionIdentifier(out IntPtr s); int GetSessionInstanceIdentifier(out IntPtr s); int GetProcessId(out uint pid);
}
[Guid("C02216F6-8C67-4B5B-9D00-D008E73E0064"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioMeterInformation { int GetPeakValue(out float v); }
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator { }

public static class AudioPeak {
  public static List<object> Meters(uint[] pids) {
    var list = new List<object>();
    var en = (IMMDeviceEnumerator)new MMDeviceEnumerator();
    IMMDevice dev; en.GetDefaultAudioEndpoint(0, 1, out dev);
    object o; var iid = typeof(IAudioSessionManager2).GUID; dev.Activate(ref iid, 23, IntPtr.Zero, out o);
    IAudioSessionEnumerator se; ((IAudioSessionManager2)o).GetSessionEnumerator(out se);
    int n; se.GetCount(out n);
    for (int i = 0; i < n; i++) {
      IAudioSessionControl2 s; se.GetSession(i, out s);
      uint pid; s.GetProcessId(out pid);
      if (Array.IndexOf(pids, pid) >= 0) list.Add(s);
    }
    return list;
  }
  public static float Peak(object session) { float v; ((IAudioMeterInformation)session).GetPeakValue(out v); return v; }
}
"@

$pids = [uint32[]]@(Get-Process -Name $Process -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
if ($pids.Count -eq 0) { "no process $Process"; exit 1 }
$meters = [AudioPeak]::Meters($pids)
if ($meters.Count -eq 0) { "no audio session for $Process"; exit 1 }
$max = 0.0; $sum = 0.0; $count = 0
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
  $p = 0.0
  foreach ($m in $meters) { $v = [AudioPeak]::Peak($m); if ($v -gt $p) { $p = $v } }
  if ($p -gt $max) { $max = $p }
  $sum += $p; $count++
  Start-Sleep -Milliseconds 50
}
"peak max {0:N3} avg {1:N3} over {2} samples, {3} session(s)" -f $max, ($sum / [Math]::Max($count, 1)), $count, $meters.Count

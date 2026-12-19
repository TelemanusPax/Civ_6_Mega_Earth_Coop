using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using Microsoft.Win32;

namespace MegaEarthCoop
{
    /// <summary>Starts Steam and the game, and follows what the lobby script in the game reports.</summary>
    internal static class GameRun
    {
        private static readonly Regex Report = new Regex(@"\[MegaEarth\] (?<kind>STATUS|ERROR|LOBBY OPEN) ?(?<text>.*)");

        public static bool IsRunning()
        {
            return new[] { "CivilizationVI", "CivilizationVI_DX12" }.Any(name => Process.GetProcessesByName(name).Length > 0);
        }

        public static void WaitForSteam(Action<string> status)
        {
            if (IsSteamReady()) return;
            status("Waiting for Steam. Log in if it asks you to ...");
            Process.Start(Path.Combine(GameInstall.SteamFolder(), "steam.exe"));
            for (var clock = Stopwatch.StartNew(); clock.Elapsed < TimeSpan.FromMinutes(3); Thread.Sleep(1000))
                if (IsSteamReady()) return;
            throw new TimeoutException("Steam is not ready. Start Steam, log in and try again.");
        }

        private static bool IsSteamReady()
        {
            const string key = @"HKEY_CURRENT_USER\Software\Valve\Steam\ActiveProcess";
            int process = Registry.GetValue(key, "pid", 0) as int? ?? 0, user = Registry.GetValue(key, "ActiveUser", 0) as int? ?? 0;
            return user != 0 && Process.GetProcessesByName("steam").Any(steam => steam.Id == process);
        }

        public static Process Start(string gameFolder)
        {
            var file = GameInstall.Executable(gameFolder);
            var start = new ProcessStartInfo(file) { WorkingDirectory = Path.GetDirectoryName(file), UseShellExecute = false };
            // Without these the game would end at once and let Steam start it again, out of our sight.
            start.EnvironmentVariables["SteamAppId"] = GameInstall.SteamId;
            start.EnvironmentVariables["SteamGameId"] = GameInstall.SteamId;
            return Process.Start(start);
        }

        /// <summary>Passes on every report of the lobby script, as kind and text. Returns when the game has ended.</summary>
        public static void Follow(Process game, Action<string, string> report)
        {
            var log = Path.Combine(GameInstall.Logs, "Lua.log");
            long position = 0;
            var patches = RunningPatch.For(game);
            while (!game.WaitForExit(1000))
            {
                foreach (var patch in patches) patch.Update();
                // The game starts a new log, so one from before its start is from the last time.
                if (!File.Exists(log) || File.GetLastWriteTime(log) < game.StartTime) continue;
                using (var file = new FileStream(log, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    if (file.Length < position) position = 0;
                    file.Position = position;
                    var bytes = new byte[file.Length - position];
                    int read = 0, got;
                    while (read < bytes.Length && (got = file.Read(bytes, read, bytes.Length - read)) > 0) read += got;
                    // Only whole lines; the rest is read again next time. Counting bytes keeps the place exact
                    // even if a line is not valid UTF-8.
                    if (read == 0) continue;
                    int complete = Array.LastIndexOf(bytes, (byte)'\n', read - 1) + 1;
                    if (complete == 0) continue;
                    position += complete;
                    var text = System.Text.Encoding.UTF8.GetString(bytes, 0, complete);
                    foreach (Match match in Report.Matches(text))
                        report(match.Groups["kind"].Value, match.Groups["text"].Value.Trim());
                }
            }
        }
    }
}

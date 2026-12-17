using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace MegaEarthCoop
{
    /// <summary>Where things are on this PC.</summary>
    internal static class GameInstall
    {
        public const string SteamId = "289070";
        private const string Name = "Sid Meier's Civilization VI";

        /// <summary>The game's folder in one of the Steam libraries, or null.</summary>
        public static string Find()
        {
            return SteamLibraries().Select(library => Path.Combine(library, "steamapps", "common", Name))
                .FirstOrDefault(folder => File.Exists(Executable(folder)));
        }

        /// <summary>The DirectX 11 version. The engine limits can only be raised in this one.</summary>
        public static string Executable(string gameFolder)
        {
            return Path.Combine(gameFolder, "Base", "Binaries", "Win64Steam", "CivilizationVI.exe");
        }

        public static string Mods { get { return Path.Combine(Documents, "Mods"); } }

        public static string MultiplayerSaves { get { return Path.Combine(Documents, "Saves", "Multi"); } }

        private static string Documents
        {
            get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "My Games", Name); }
        }

        public static string Logs { get { return Path.Combine(AppData, "Logs"); } }

        public static string UserOptions { get { return Path.Combine(AppData, "UserOptions.txt"); } }

        private static string AppData
        {
            get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Firaxis Games", Name); }
        }

        public static string SteamFolder()
        {
            return Registry.GetValue(@"HKEY_CURRENT_USER\Software\Valve\Steam", "SteamPath", null) as string
                ?? Registry.GetValue(@"HKEY_LOCAL_MACHINE\SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath", null) as string;
        }

        private static IEnumerable<string> SteamLibraries()
        {
            var steam = SteamFolder();
            if (steam == null) yield break;
            yield return steam;
            var list = Path.Combine(steam, "steamapps", "libraryfolders.vdf");
            if (!File.Exists(list)) yield break;
            foreach (Match match in Regex.Matches(File.ReadAllText(list), "\"path\"\\s+\"([^\"]+)\""))
                yield return match.Groups[1].Value.Replace(@"\\", @"\");
        }
    }
}

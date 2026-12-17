using System;
using System.IO;

namespace MegaEarthCoop
{
    /// <summary>Copies the mods of the pack to the game's Mods folder and completes them from the game's own files.</summary>
    internal static class ModInstaller
    {
        public static void Install(string packMods, string gameFolder, string modsFolder)
        {
            // The parts made from the game's files come first, so a problem with them changes nothing yet.
            LobbyScreen.Write(gameFolder, Path.Combine(packMods, "MegaEarthLobby", "UI", "StagingRoom.lua"));
            UnitArt.Write(gameFolder, Path.Combine(packMods, "MegaEarthUnits", "UnitSizes.txt"),
                Path.Combine(packMods, "MegaEarthUnits", "ArtDefs", "Units.artdef"));

            Directory.CreateDirectory(modsFolder);
            foreach (var mod in Directory.GetDirectories(packMods))
            {
                var target = Path.Combine(modsFolder, Path.GetFileName(mod));
                if (Directory.Exists(target)) Directory.Delete(target, true);
                Copy(mod, target);
            }
        }

        /// <summary>
        /// Takes our mods out of the game again. The game switches on every mod in its Mods folder for all games,
        /// so they would otherwise change the player's other games too. Only folders with our own mod file are touched.
        /// </summary>
        public static int Remove(string modsFolder)
        {
            int removed = 0;
            if (!Directory.Exists(modsFolder)) return removed;
            foreach (var folder in Directory.GetDirectories(modsFolder, "MegaEarth*"))
            {
                var modinfo = Path.Combine(folder, Path.GetFileName(folder) + ".modinfo");
                if (!File.Exists(modinfo) || File.ReadAllText(modinfo).IndexOf("<Authors>Mega Earth Co-op", StringComparison.Ordinal) < 0) continue;
                Directory.Delete(folder, true);
                removed++;
            }
            return removed;
        }

        private static void Copy(string from, string to)
        {
            Directory.CreateDirectory(to);
            foreach (var file in Directory.GetFiles(from)) File.Copy(file, Path.Combine(to, Path.GetFileName(file)));
            foreach (var folder in Directory.GetDirectories(from)) Copy(folder, Path.Combine(to, Path.GetFileName(folder)));
        }
    }
}

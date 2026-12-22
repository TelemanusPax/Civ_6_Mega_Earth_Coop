using System;
using System.IO;
using System.Xml.Serialization;

namespace MegaEarthCoop
{
    /// <summary>The choices in the launcher's window, remembered for the next start.</summary>
    public sealed class Settings
    {
        public bool Join = false;
        public string Room = "mega-earth";

        // For hosting
        public string SavedGame = ""; // continue this game; empty for a new one
        public int CityStates = 20;
        public string AIDifficulty = "DIFFICULTY_PRINCE";
        public string GameSpeed = "GAMESPEED_STANDARD";
        public string StartEra = "ERA_ANCIENT";
        public int LastEra = 0; // chronological number of the era (Classical 2 ... Information 8), 0 for no limit
        public bool SameTeam = true, NoTurnLimit = false;
        public bool LongEras = true, FastMovement = true, NoUpkeep = true, NoLoyalty = true, RemovableDistricts = true;
        public bool TripleBuilders = true, ResourceDistricts = true;
        public bool UnitCosts = true, Militia = true, TripleAmenities = true, LongerRange = true, WiderSight = true;

        // The player's own LobbyZone option while ours is in place, see LobbyZone.cs. Null if nothing is replaced.
        public string ReplacedLobbyZone;

        public static readonly string Folder = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MegaEarthCoop");

        private static readonly string FileName = Path.Combine(Folder, "settings.xml");

        public static Settings Load()
        {
            try
            {
                using (var file = File.OpenRead(FileName)) return (Settings)new XmlSerializer(typeof(Settings)).Deserialize(file);
            }
            catch (Exception error) when (error is IOException || error is InvalidOperationException || error is UnauthorizedAccessException)
            {
                return new Settings(); // none yet, or damaged
            }
        }

        public void Save()
        {
            Directory.CreateDirectory(Folder);
            using (var file = File.Create(FileName)) new XmlSerializer(typeof(Settings)).Serialize(file, this);
        }
    }
}

using System;
using System.Globalization;
using System.IO;
using System.Text;

namespace MegaEarthCoop
{
    /// <summary>
    /// Tells the lobby script in the game what to do once the main menu is up.
    /// mods/MegaEarthLobby/UI/Test.lua describes the fields.
    /// </summary>
    internal static class Ticket
    {
        private const int Players = 2;

        public static void Write(string modsFolder, Settings settings, string packVersion)
        {
            var text = new StringBuilder("MegaEarthTicket = {\n");
            Add(text, "Id", Guid.NewGuid().ToString());
            Add(text, "Created", DateTimeOffset.UtcNow.ToUnixTimeSeconds());
            Add(text, "Mode", settings.Join ? "JOIN" : "HOST");
            Add(text, "Room", settings.Room);
            Add(text, "Zone", LobbyZone.Of(settings.Room));
            Add(text, "Version", packVersion);
            if (!settings.Join && settings.SavedGame.Length > 0) Add(text, "SavedGame", settings.SavedGame);
            else if (!settings.Join)
            {
                Add(text, "Humans", Players);
                Add(text, "SameTeam", settings.SameTeam);
                Add(text, "AIDifficulty", settings.AIDifficulty);
                text.Append("\tOptions = {\n");
                AddOption(text, "GameSpeeds", settings.GameSpeed);
                AddOption(text, "CityStateCount", settings.CityStates);
                AddOption(text, "TurnLimit", settings.NoTurnLimit ? "TURNLIMIT_NONE" : "TURNLIMIT_GAMESPEED");
                AddOption(text, "GameStartEra", settings.StartEra);
                AddOption(text, "MegaEarthLastEra", settings.LastEra);
                AddOption(text, "MegaEarthEras", settings.LongEras);
                AddOption(text, "MegaEarthMovement", settings.FastMovement);
                AddOption(text, "MegaEarthUpkeep", settings.NoUpkeep);
                AddOption(text, "MegaEarthLoyalty", settings.NoLoyalty);
                AddOption(text, "MegaEarthDistricts", settings.RemovableDistricts);
                AddOption(text, "MegaEarthBuilders", settings.TripleBuilders);
                AddOption(text, "MegaEarthResourceDistricts", settings.ResourceDistricts);
                AddOption(text, "MegaEarthUnitCosts", settings.UnitCosts);
                AddOption(text, "MegaEarthMilitia", settings.Militia);
                AddOption(text, "MegaEarthAmenities", settings.TripleAmenities);
                AddOption(text, "MegaEarthRange", settings.LongerRange);
                AddOption(text, "MegaEarthSight", settings.WiderSight);
                text.Append("\t},\n");
            }
            Save(modsFolder, text.Append("};\n").ToString());
        }

        /// <summary>Without a ticket the game starts as usual.</summary>
        public static void Clear(string modsFolder)
        {
            Save(modsFolder, "MegaEarthTicket = { Mode = \"NONE\" };\n");
        }

        private static void Save(string modsFolder, string text)
        {
            File.WriteAllText(Path.Combine(modsFolder, "MegaEarthLobby", "UI", "MegaEarthTicket.lua"), text, new UTF8Encoding(false));
        }

        private static void Add(StringBuilder text, string name, object value)
        {
            text.Append('\t').Append(name).Append(" = ").Append(Lua(value)).Append(",\n");
        }

        private static void AddOption(StringBuilder text, string name, object value)
        {
            text.Append("\t\t{ ").Append(Lua(name)).Append(", ").Append(Lua(value)).Append(" },\n");
        }

        private static string Lua(object value)
        {
            if (value is bool) return (bool)value ? "true" : "false";
            if (value is string) return "\"" + ((string)value).Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
            return Convert.ToString(value, CultureInfo.InvariantCulture);
        }
    }
}

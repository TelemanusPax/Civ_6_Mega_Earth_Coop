using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace MegaEarthCoop
{
    /// <summary>
    /// Civilization VI has an option "LobbyZone": the list of internet games only shows games of the same zone.
    /// A number made from the room name gives the two players a private room, so they find each other at once.
    /// The player's own value comes back when the game has ended.
    /// </summary>
    internal static class LobbyZone
    {
        private static readonly Regex Line = new Regex(@"^LobbyZone\b[ \t]*(?<value>[^\r\n]*)", RegexOptions.Multiline);

        public static uint Of(string room)
        {
            uint hash = Encoding.UTF8.GetBytes(room.ToLowerInvariant()).Aggregate(2166136261, (h, b) => (h ^ b) * 16777619) & 0x7FFFFFFF;
            return hash == 0 ? 1 : hash;
        }

        public static void Set(Settings settings)
        {
            var before = Replace(Of(settings.Room).ToString());
            if (settings.ReplacedLobbyZone != null) return; // still has the player's own value from an earlier start
            settings.ReplacedLobbyZone = before;
            settings.Save();
        }

        public static void Restore(Settings settings)
        {
            if (settings.ReplacedLobbyZone == null) return;
            Replace(settings.ReplacedLobbyZone);
            settings.ReplacedLobbyZone = null;
            settings.Save();
        }

        /// <summary>Returns the value that was there before.</summary>
        private static string Replace(string value)
        {
            var text = File.Exists(GameInstall.UserOptions) ? File.ReadAllText(GameInstall.UserOptions) : "";
            var match = Line.Match(text);
            if (match.Success) text = text.Substring(0, match.Index) + "LobbyZone " + value + text.Substring(match.Index + match.Length);
            else
            {
                // The game has not been started on this PC yet. A file without the game's version line counts as
                // outdated, and the game would replace it with its defaults before reading the zone.
                if (text.Trim().Length == 0) text = ";Altering this number will cause the app to overwrite this file with defaults\nVersion 1\n";
                text += "\n[Multiplayer]\nLobbyZone " + value + "\n";
            }
            Directory.CreateDirectory(Path.GetDirectoryName(GameInstall.UserOptions));
            File.WriteAllText(GameInstall.UserOptions, text, new UTF8Encoding(false));
            return match.Groups["value"].Value;
        }
    }
}

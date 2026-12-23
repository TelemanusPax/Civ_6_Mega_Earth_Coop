using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;

namespace MegaEarthCoop
{
    /// <summary>
    /// Changes one program of the running game: shorter AI turns with the same decisions, and districts on strategic
    /// resources. The game loads its rules for each match, so this has to look for them all the time.
    /// Only the game's memory changes, never its files. docs/engine-limits.md has the details.
    /// </summary>
    internal sealed class RunningPatch
    {
        private readonly string moduleName;

        // Some of the code uses memory of its own. Its address goes where 8 bytes end in five 5Ah: the first three are
        // added to it. Most code is kept there too, as the program has little free room ("data" lines). Five 5Bh stand for
        // the program's own address.
        private const uint MemorySize = 0x400000;
        private const uint RulesThreadAt = 0x10;
        private const uint ModuleStartAt = 0x18; // the code there needs to know where the program is
        private const uint SightSwitchAt = 0x28; // tools/engine/rules/territory_sight.s
        private const uint NotedPlayersAt = 0x100; // tools/engine/rules/city_news.s: what is still to be copied
        private const uint NotedRecordsAt = 0x200;
        private const uint NotedAt = 0x148;

        private struct Change
        {
            public uint At;
            public byte[] Old, New;
            public bool[] IsAddress; // these bytes of New are the address of the memory or of the program
        }

        private readonly Process game;
        private readonly List<Change> changes = new List<Change>();
        private readonly List<Change> code = new List<Change>(); // At is a place in the memory
        private uint timestamp;
        private ulong added; // memory for the code, the same one for every match
        private uint rulesThread; // the last one that the code noted there

        /// <summary>All of them for this game. The caller runs Update() on each about once a second.</summary>
        public static RunningPatch[] For(Process game)
        {
            return new[]
            {
                new RunningPatch(game, "rules.txt", "GameCore_XP2_FinalRelease.dll"),
                new RunningPatch(game, "display.txt", "CivilizationVI.exe")
            };
        }

        private RunningPatch(Process game, string resource, string moduleName)
        {
            this.game = game;
            this.moduleName = moduleName;
            using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(resource))
            using (var reader = new StreamReader(stream))
            {
                string line;
                while ((line = reader.ReadLine()) != null)
                {
                    var part = line.Split(' ');
                    if (part[0] == "timestamp") timestamp = uint.Parse(part[1], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                    else if (part[0] == "change")
                        changes.Add(Parse(part));
                    else if (part[0] == "data")
                        code.Add(Parse(new[] { part[0], part[1], "", part[2] }));
                }
            }
        }

        /// <summary>Changes the program if it is loaded and not changed yet. Returns a line for the log, or null.</summary>
        public string Update()
        {
            try
            {
                return Apply();
            }
            catch (Win32Exception) when (game.WaitForExit(5000))
            {
                return null; // the game was closing
            }
        }

        private string Apply()
        {
            ulong start = FindModule();
            if (start == 0) return null;
            using (var memory = new GameMemory(game.Id))
            {
                if (changes.All(change => IsDone(memory, start, change))) return PlaceRulesThread(memory);
                var header = new byte[4];
                if (!memory.TryRead(start + 0x3C, header)) return null; // it was unloaded just now
                if (!memory.TryRead(start + BitConverter.ToUInt32(header, 0) + 8, header)) return null;
                if (BitConverter.ToUInt32(header, 0) != timestamp)
                    throw new EnginePatchException("This version of the game is not supported. Look for a new version of the launcher.");
                if (added == 0 && (code.Count > 0 || changes.Any(change => change.IsAddress.Contains(true)))) added = memory.Allocate(MemorySize);
                if (added != 0)
                {
                    // Each match loads the program anew, maybe somewhere else, and starts with the switch off and nothing noted.
                    memory.Write(added + ModuleStartAt, BitConverter.GetBytes(start));
                    memory.Write(added + SightSwitchAt, new byte[1]);
                    memory.Write(added + NotedPlayersAt, new byte[0x40]); memory.Write(added + NotedPlayersAt + 0x80, new byte[0x40]);
                    memory.Write(added + NotedRecordsAt, new byte[0x80]);
                    memory.Write(added + NotedAt, new byte[0x18]);
                    foreach (var part in code) memory.Write(added + part.At, WithAddress(part, start));
                }
                memory.Suspend();
                try
                {
                    var wrong = changes.FindIndex(change => !Holds(memory, start, change, change.Old));
                    if (wrong >= 0)
                        throw new EnginePatchException(moduleName + " is not as expected at " + changes[wrong].At.ToString("X") + ".");
                    foreach (var change in changes) memory.Write(start + change.At, WithAddress(change, start));
                }
                finally
                {
                    memory.Resume();
                }
                if (!changes.All(change => IsDone(memory, start, change)))
                    throw new EnginePatchException("The changes to " + moduleName + " did not take effect.");
            }
            return "Changed " + moduleName + " at " + start.ToString("X") + " in " + changes.Count + " places";
        }

        // tools/engine/rules/trade_routes.s notes the thread at the start of each turn.
        private string PlaceRulesThread(GameMemory memory)
        {
            var id = new byte[4];
            if (added == 0 || !memory.TryRead(added + RulesThreadAt, id)) return null;
            uint thread = BitConverter.ToUInt32(id, 0);
            if (thread == 0 || thread == rulesThread) return null;
            rulesThread = thread;
            return RulesThread.Place(game, thread);
        }

        private static Change Parse(string[] part)
        {
            var change = new Change
            {
                At = uint.Parse(part[1], NumberStyles.HexNumber, CultureInfo.InvariantCulture),
                Old = Bytes(part[2]),
                New = Bytes(part[3])
            };
            change.IsAddress = new bool[change.New.Length];
            for (int i = 0; i + 8 <= change.New.Length; i++)
                if (!change.IsAddress[i] && change.New[i + 7] >= 0x5A && change.New[i + 7] <= 0x5B
                    && Enumerable.Range(i + 3, 5).All(j => change.New[j] == change.New[i + 7]))
                    for (int j = 0; j < 8; j++) change.IsAddress[i + j] = true;
            return change;
        }

        private byte[] WithAddress(Change change, ulong start)
        {
            var bytes = (byte[])change.New.Clone();
            for (int i = 0; i + 8 <= bytes.Length; i++)
                if (change.IsAddress[i])
                {
                    ulong offset = bytes[i] | (ulong)bytes[i + 1] << 8 | (ulong)bytes[i + 2] << 16;
                    BitConverter.GetBytes((change.New[i + 7] == 0x5A ? added : start) + offset).CopyTo(bytes, i);
                    i += 7;
                }
            return bytes;
        }

        private static bool IsDone(GameMemory memory, ulong start, Change change)
        {
            var found = new byte[change.New.Length];
            return memory.TryRead(start + change.At, found)
                && Enumerable.Range(0, found.Length).All(i => change.IsAddress[i] || found[i] == change.New[i]);
        }

        private static bool Holds(GameMemory memory, ulong start, Change change, byte[] expected)
        {
            var found = new byte[expected.Length];
            return memory.TryRead(start + change.At, found) && found.SequenceEqual(expected);
        }

        private ulong FindModule()
        {
            try
            {
                game.Refresh();
                foreach (ProcessModule module in game.Modules)
                    if (string.Equals(module.ModuleName, moduleName, StringComparison.OrdinalIgnoreCase))
                        return (ulong)module.BaseAddress;
            }
            catch (Win32Exception) { } // the list changed while Windows read it, or the game is closing
            catch (InvalidOperationException) { }
            return 0;
        }

        private static byte[] Bytes(string text)
        {
            return Enumerable.Range(0, text.Length / 2).Select(i => Convert.ToByte(text.Substring(2 * i, 2), 16)).ToArray();
        }
    }
}

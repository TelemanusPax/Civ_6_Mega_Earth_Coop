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

        // Some of the code uses memory of its own. These bytes are where its address goes.
        private static readonly byte[] MemoryMark = Enumerable.Repeat((byte)0x5A, 8).ToArray();
        private const uint MemorySize = 0x100000;
        private const uint RulesThreadAt = 0x10;

        private struct Change
        {
            public uint At;
            public byte[] Old, New;
            public bool[] IsAddress; // these bytes of New are the address of the memory
        }

        private readonly Process game;
        private readonly List<Change> changes = new List<Change>();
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
                if (added == 0 && changes.Any(change => change.IsAddress.Contains(true))) added = memory.Allocate(MemorySize);
                memory.Suspend();
                try
                {
                    var wrong = changes.FindIndex(change => !Holds(memory, start, change, change.Old));
                    if (wrong >= 0)
                        throw new EnginePatchException(moduleName + " is not as expected at " + changes[wrong].At.ToString("X") + ".");
                    foreach (var change in changes) memory.Write(start + change.At, WithAddress(change));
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
            return RulesThread.KeepOnOneCore(thread)
                ? "Keeping the rules thread " + thread + " on one core"
                : "The rules thread stays on all cores";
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
                if (change.New.Skip(i).Take(8).SequenceEqual(MemoryMark))
                    for (int j = 0; j < 8; j++) change.IsAddress[i + j] = true;
            return change;
        }

        private byte[] WithAddress(Change change)
        {
            var bytes = (byte[])change.New.Clone();
            for (int i = 0; i < bytes.Length; i++)
                if (change.IsAddress[i] && (i == 0 || !change.IsAddress[i - 1])) BitConverter.GetBytes(added).CopyTo(bytes, i);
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

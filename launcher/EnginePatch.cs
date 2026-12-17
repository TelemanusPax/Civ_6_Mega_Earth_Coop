using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;

namespace MegaEarthCoop
{
    internal sealed class EnginePatchException : Exception
    {
        public EnginePatchException(string message) : base(message) { }
    }

    /// <summary>
    /// Raises two fixed limits of the running game, which are too low for a map of this size.
    /// Only the game's memory changes, never its files. docs/engine-limits.md has the details.
    /// </summary>
    internal sealed class EnginePatch
    {
        private const uint NothingYet = 0, Constructed = 1; // values of the list's "next free number" that are safe

        private readonly EngineTable table = EngineTable.Load();
        private readonly GameMemory memory;
        private readonly Dictionary<string, ulong> moved = new Dictionary<string, ulong>();

        private EnginePatch(GameMemory memory) { this.memory = memory; }

        /// <summary>Waits until the game's program is ready in memory, then changes it. Returns a line for the log.</summary>
        public static string Apply(Process game, TimeSpan timeout)
        {
            using (var memory = new GameMemory(game.Id))
                return new EnginePatch(memory).Run(game, timeout);
        }

        private string Run(Process game, TimeSpan timeout)
        {
            var clock = Stopwatch.StartNew();
            // Steam's wrapper unpacks the program first. The list's constructor runs right after that.
            while (FirstDifference() != null || ReadNext() == NothingYet)
            {
                if (game.HasExited) throw new EnginePatchException("The game closed before it was ready.");
                if (clock.Elapsed > timeout)
                    throw new EnginePatchException("This is not game version " + table.Version + " (" + FirstDifference() + ").");
                Thread.Sleep(1);
            }
            var ready = clock.ElapsedMilliseconds;

            memory.Suspend();
            try
            {
                var difference = FirstDifference();
                if (difference != null) throw new EnginePatchException("The game's program changed (" + difference + ").");
                var next = ReadNext();
                if (next != Constructed)
                    throw new EnginePatchException("The game had already started drawing (" + next + ").");
                Write();
            }
            finally
            {
                memory.Resume();
            }
            return string.Format("Raised the engine limits: ready after {0} ms, done after {1} ms, arrays at {2}", ready,
                clock.ElapsedMilliseconds, string.Join(", ", moved.Select(m => m.Key + " " + m.Value.ToString("X"))));
        }

        private void Write()
        {
            foreach (var array in table.Arrays)
                moved[array.Key] = memory.AllocateNear(table.Base, array.Value.EntrySize * table.Capacity);
            ulong copy = memory.AllocateNear(table.Base, table.CopyLength);

            var function = memory.Read(table.Base + table.CopyStart, (int)table.CopyLength);
            foreach (var reference in table.CopyReferences)
                Put(function, reference.At - table.CopyStart, NewValue(reference));
            foreach (var call in table.CopyCalls)
                Put(function, call.At - table.CopyStart, Distance(copy + (call.At - table.CopyStart) + 4, table.Base + call.Target));
            memory.Write(copy, function);
            memory.Protect(copy, function.Length, GameMemory.ExecuteRead);

            var changes = new Dictionary<uint, int>();
            foreach (var number in table.Numbers) changes.Add(number.At, (int)number.New);
            foreach (var reference in table.References) changes.Add(reference.At, NewValue(reference));
            foreach (var caller in table.Callers) changes.Add(caller, Distance(table.Base + caller + 4, copy));
            foreach (var change in changes) memory.Write(table.Base + change.Key, BitConverter.GetBytes(change.Value));
            foreach (var change in changes)
                if (BitConverter.ToInt32(memory.Read(table.Base + change.Key, 4), 0) != change.Value)
                    throw new EnginePatchException("A change at " + change.Key.ToString("X") + " did not take effect.");
        }

        private int NewValue(EngineTable.Reference reference)
        {
            long distance = (long)(moved[reference.Array] + reference.Offset) - (long)(table.Base + reference.From);
            if (distance % reference.Divide != 0) throw new InvalidOperationException("Unaligned array");
            return checked((int)(distance / reference.Divide));
        }

        private int OldValue(EngineTable.Reference reference)
        {
            return (int)((table.Arrays[reference.Array].Address + (long)reference.Offset - reference.From) / reference.Divide);
        }

        private static int Distance(ulong from, ulong to) { return checked((int)((long)to - (long)from)); }

        private static void Put(byte[] data, uint at, int value) { BitConverter.GetBytes(value).CopyTo(data, (int)at); }

        private uint ReadNext()
        {
            var value = new byte[4];
            return memory.TryRead(table.Base + table.Next, value) ? BitConverter.ToUInt32(value, 0) : NothingYet;
        }

        /// <summary>The first place that does not hold what the table expects, or null if everything matches.</summary>
        private string FirstDifference()
        {
            if (expected == null) expected = Expected();
            uint start = expected.Keys.Min(), end = expected.Keys.Max() + 4;
            if (code == null) code = new byte[end - start];
            if (!memory.TryRead(table.Base + start, code)) return "not loaded";
            foreach (var place in expected)
            {
                int found = BitConverter.ToInt32(code, (int)(place.Key - start));
                if (found != place.Value) return string.Format("{0:X}: {1:X} instead of {2:X}", place.Key, found, place.Value);
            }
            return null;
        }

        private Dictionary<uint, int> expected;
        private byte[] code;

        private Dictionary<uint, int> Expected()
        {
            var values = new Dictionary<uint, int>();
            foreach (var number in table.Numbers) values.Add(number.At, (int)number.Old);
            foreach (var reference in table.References) values.Add(reference.At, OldValue(reference));
            foreach (var reference in table.CopyReferences) values.Add(reference.At, OldValue(reference));
            foreach (var call in table.CopyCalls) values.Add(call.At, (int)((long)call.Target - (call.At + 4)));
            foreach (var caller in table.Callers) values.Add(caller, (int)((long)table.CopyStart - (caller + 4)));
            return values;
        }
    }
}

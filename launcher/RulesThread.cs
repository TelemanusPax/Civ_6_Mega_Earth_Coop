using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;

namespace MegaEarthCoop
{
    /// <summary>
    /// Two threads of the game do most of the work of an AI turn: one works out the rules, the other prepares the display.
    /// Windows moves the first from core to core, which costs it what the old core had in its cache each time. It also packs
    /// all threads of the game on the cores next to one cache, two on a core, and leaves the others nearly idle. This gives
    /// each of the two a core of its own, side by side, and the rest of the game the other cores: 14 % shorter AI turns on
    /// a processor with twice 4 cores. It is a preference, not a lock, and only the game is affected.
    /// </summary>
    internal static class RulesThread
    {
        private const uint ThreadSetLimitedInformation = 0x0400, ThreadQueryInformation = 0x0040, ProcessSetLimitedInformation = 0x2000;
        private const int EntrySize = 32;
        private const int FewestCores = 6;  // below that, the game's other threads need every core
        private const int EnoughForOthers = 4;

        /// <summary>Says what was done. If this PC or this Windows does not allow it, the game runs as before.</summary>
        public static string Place(Process game, uint rulesThread)
        {
            var everything = Processors();
            var all = everything.Where(p => p.Speed == everything.Max(q => q.Speed)).ToList();
            if (CountCores(all) < FewestCores) return "The rules thread stays on all cores";

            // The last core, as Windows fills the cores from the first one. If the cores next to the first cache are enough
            // for the game, it is one of those.
            int firstCache = all.Min(p => p.Cache);
            if (CountCores(all.Where(p => p.Cache == firstCache)) >= FewestCores) all = all.Where(p => p.Cache == firstCache).ToList();
            var rules = all.Where(p => p.Core == all.Max(q => q.Core)).ToList();
            if (!KeepThread(rulesThread, rules)) return "The rules thread stays on all cores";

            // Next to it the display. The two hand a lot of data to each other, so they share a cache.
            var together = all.Where(p => p.Cache == rules[0].Cache && p.Core != rules[0].Core).ToList();
            uint displayThread = FirstThread(game);
            string said = "Keeping the rules thread " + rulesThread + " on core " + rules[0].Core;
            if (together.Count == 0 || displayThread == 0) return said;
            var display = together.Where(p => p.Core == together.Max(q => q.Core)).ToList();
            var others = everything.Where(p => p.Core != rules[0].Core && p.Core != display[0].Core).ToList();
            var elsewhere = others.Where(p => p.Cache != rules[0].Cache).ToList();
            if (CountCores(elsewhere) >= EnoughForOthers) others = elsewhere;
            if (!KeepOthers(game, others)) return said;
            KeepThread(displayThread, display);
            return said + ", the display on core " + display[0].Core + ", the rest on " + CountCores(others) + " other cores";
        }

        private static bool KeepThread(uint threadId, List<Processor> processors)
        {
            var thread = OpenThread(ThreadSetLimitedInformation, false, threadId);
            if (thread == IntPtr.Zero) return false;
            try
            {
                return SetThreadSelectedCpuSets(thread, processors.Select(p => p.Id).ToArray(), (uint)processors.Count);
            }
            finally
            {
                CloseHandle(thread);
            }
        }

        private static bool KeepOthers(Process game, List<Processor> processors)
        {
            var process = OpenProcess(ProcessSetLimitedInformation, false, (uint)game.Id);
            if (process == IntPtr.Zero) return false;
            try
            {
                return SetProcessDefaultCpuSets(process, processors.Select(p => p.Id).ToArray(), (uint)processors.Count);
            }
            finally
            {
                CloseHandle(process);
            }
        }

        // The thread a program starts with prepares its display.
        private static uint FirstThread(Process game)
        {
            uint first = 0;
            long earliest = long.MaxValue;
            game.Refresh();
            foreach (ProcessThread thread in game.Threads)
            {
                var handle = OpenThread(ThreadQueryInformation, false, (uint)thread.Id);
                if (handle == IntPtr.Zero) continue;
                if (GetThreadTimes(handle, out long created, out _, out _, out _) && created < earliest)
                {
                    earliest = created;
                    first = (uint)thread.Id;
                }
                CloseHandle(handle);
            }
            return first;
        }

        private struct Processor
        {
            public uint Id;
            public int Group, Core, Cache, Speed;
        }

        private static List<Processor> Processors()
        {
            var all = new List<Processor>();
            GetSystemCpuSetInformation(null, 0, out uint size, IntPtr.Zero, 0);
            var data = new byte[size];
            if (size == 0 || !GetSystemCpuSetInformation(data, size, out size, IntPtr.Zero, 0)) return all;
            for (int at = 0; at + EntrySize <= size; at += Math.Max(EntrySize, BitConverter.ToInt32(data, at)))
                all.Add(new Processor
                {
                    Id = BitConverter.ToUInt32(data, at + 8),
                    Group = BitConverter.ToUInt16(data, at + 12),
                    Core = data[at + 15],
                    Cache = data[at + 16],
                    Speed = data[at + 18]
                });
            return all.Where(p => p.Group == 0).ToList();
        }

        private static int CountCores(IEnumerable<Processor> processors)
        {
            return processors.Select(p => p.Core).Distinct().Count();
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool GetSystemCpuSetInformation(byte[] information, uint length, out uint returned, IntPtr process, uint flags);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetThreadSelectedCpuSets(IntPtr thread, uint[] ids, uint count);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetProcessDefaultCpuSets(IntPtr process, uint[] ids, uint count);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr OpenProcess(uint access, bool inherit, uint process);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool GetThreadTimes(IntPtr thread, out long created, out long ended, out long kernel, out long user);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr OpenThread(uint access, bool inherit, uint threadId);

        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr handle);
    }
}

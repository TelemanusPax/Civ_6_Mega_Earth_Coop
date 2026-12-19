using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace MegaEarthCoop
{
    /// <summary>
    /// The game works out the AI turns on one thread, which Windows moves from core to core. Each move costs it what the
    /// old core had in its cache. This asks Windows to keep that thread on one core. It is a preference, not a lock, and
    /// only this thread of the game is affected.
    /// </summary>
    internal static class RulesThread
    {
        private const uint SetLimitedInformation = 0x0400;
        private const int EntrySize = 32;
        private const int FewestCores = 6; // below that, the game's other threads need every core

        /// <summary>Returns false if this PC or this Windows does not allow it. The game then runs as before.</summary>
        public static bool KeepOnOneCore(uint threadId)
        {
            var processors = ChooseCore();
            if (processors.Length == 0) return false;
            var thread = OpenThread(SetLimitedInformation, false, threadId);
            if (thread == IntPtr.Zero) return false;
            try
            {
                return SetThreadSelectedCpuSets(thread, processors, (uint)processors.Length);
            }
            finally
            {
                CloseHandle(thread);
            }
        }

        private struct Processor
        {
            public uint Id;
            public int Group, Core, Cache, Speed;
        }

        // The last core of the fastest kind, as Windows fills the cores from the first one. If the cores next to the first
        // cache are enough for the game, it is one of those.
        private static uint[] ChooseCore()
        {
            GetSystemCpuSetInformation(null, 0, out uint size, IntPtr.Zero, 0);
            var data = new byte[size];
            if (size == 0 || !GetSystemCpuSetInformation(data, size, out size, IntPtr.Zero, 0)) return new uint[0];
            var all = new List<Processor>();
            for (int at = 0; at + EntrySize <= size; at += Math.Max(EntrySize, BitConverter.ToInt32(data, at)))
                all.Add(new Processor
                {
                    Id = BitConverter.ToUInt32(data, at + 8),
                    Group = BitConverter.ToUInt16(data, at + 12),
                    Core = data[at + 15],
                    Cache = data[at + 16],
                    Speed = data[at + 18]
                });
            all = all.Where(p => p.Group == 0).ToList();
            if (all.Count == 0) return new uint[0];
            int fastest = all.Max(p => p.Speed);
            all = all.Where(p => p.Speed == fastest).ToList();
            if (CountCores(all) < FewestCores) return new uint[0];
            int cache = all.Min(p => p.Cache);
            var together = all.Where(p => p.Cache == cache).ToList();
            if (CountCores(together) >= FewestCores) all = together;
            int core = all.Max(p => p.Core);
            return all.Where(p => p.Core == core).Select(p => p.Id).ToArray();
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
        private static extern IntPtr OpenThread(uint access, bool inherit, uint threadId);

        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr handle);
    }
}

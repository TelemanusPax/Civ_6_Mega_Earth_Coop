using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

namespace MegaEarthCoop
{
    /// <summary>Reads and changes the memory of the running game.</summary>
    internal sealed class GameMemory : IDisposable
    {
        private const uint Access = 0x0008 | 0x0010 | 0x0020 | 0x0400 | 0x0800; // operate, read, write, query, suspend
        private const uint ReserveAndCommit = 0x3000;
        public const uint ReadWrite = 0x04, ExecuteRead = 0x20, ExecuteReadWrite = 0x40;

        private readonly IntPtr process;

        public GameMemory(int processId)
        {
            process = OpenProcess(Access, false, processId);
            if (process == IntPtr.Zero) throw new Win32Exception();
        }

        public bool TryRead(ulong address, byte[] buffer)
        {
            return ReadProcessMemory(process, (IntPtr)address, buffer, (IntPtr)buffer.Length, out var read)
                && (long)read == buffer.Length;
        }

        public byte[] Read(ulong address, int length)
        {
            var buffer = new byte[length];
            if (!TryRead(address, buffer)) throw new Win32Exception();
            return buffer;
        }

        public void Write(ulong address, byte[] data)
        {
            if (!VirtualProtectEx(process, (IntPtr)address, (IntPtr)data.Length, ExecuteReadWrite, out var before))
                throw new Win32Exception();
            bool written = WriteProcessMemory(process, (IntPtr)address, data, (IntPtr)data.Length, out var count)
                && (long)count == data.Length;
            int error = Marshal.GetLastWin32Error();
            VirtualProtectEx(process, (IntPtr)address, (IntPtr)data.Length, before, out _);
            if (!written) throw new Win32Exception(error);
            FlushInstructionCache(process, (IntPtr)address, (IntPtr)data.Length);
        }

        public void Protect(ulong address, int length, uint protection)
        {
            if (!VirtualProtectEx(process, (IntPtr)address, (IntPtr)length, protection, out _)) throw new Win32Exception();
        }

        /// <summary>Gets new, zeroed memory that code at <paramref name="near"/> can reach with a 32-bit distance.</summary>
        public ulong AllocateNear(ulong near, uint size)
        {
            for (ulong distance = 0x8000000; distance < 0x70000000; distance += 0x10000)
            {
                var address = VirtualAllocEx(process, (IntPtr)(near + distance), (IntPtr)size, ReserveAndCommit, ReadWrite);
                if (address != IntPtr.Zero) return (ulong)address;
            }
            throw new EnginePatchException("There is no free memory near the game's program.");
        }

        /// <summary>Memory anywhere, for code that uses whole addresses.</summary>
        public ulong Allocate(uint size)
        {
            var address = VirtualAllocEx(process, IntPtr.Zero, (IntPtr)size, ReserveAndCommit, ExecuteReadWrite);
            if (address == IntPtr.Zero) throw new Win32Exception();
            return (ulong)address;
        }

        public void Suspend() { Check(NtSuspendProcess(process)); }

        public void Resume() { Check(NtResumeProcess(process)); }

        public void Dispose() { CloseHandle(process); }

        private static void Check(int status)
        {
            if (status < 0) throw new Win32Exception("Windows refused to pause the game (0x" + status.ToString("X8") + ").");
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr OpenProcess(uint access, bool inherit, int processId);

        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr handle);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool ReadProcessMemory(IntPtr process, IntPtr address, byte[] buffer, IntPtr size, out IntPtr read);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool WriteProcessMemory(IntPtr process, IntPtr address, byte[] buffer, IntPtr size, out IntPtr written);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool VirtualProtectEx(IntPtr process, IntPtr address, IntPtr size, uint protection, out uint before);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr VirtualAllocEx(IntPtr process, IntPtr address, IntPtr size, uint type, uint protection);

        [DllImport("kernel32.dll")]
        private static extern bool FlushInstructionCache(IntPtr process, IntPtr address, IntPtr size);

        [DllImport("ntdll.dll")]
        private static extern int NtSuspendProcess(IntPtr process);

        [DllImport("ntdll.dll")]
        private static extern int NtResumeProcess(IntPtr process);
    }
}

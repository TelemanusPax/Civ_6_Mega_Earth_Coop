using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;

namespace MegaEarthCoop
{
    /// <summary>The places in the game's program that have to change. See engine/CivilizationVI.txt.</summary>
    internal sealed class EngineTable
    {
        public struct Number { public uint At, Old, New; }

        public struct Reference { public uint At, Offset, From, Divide; public string Array; }

        public struct Call { public uint At, Target; }

        public struct MovedArray { public uint Address, EntrySize; }

        public string Version;
        public uint Timestamp, Capacity, Next, CopyStart, CopyLength;
        public ulong Base;
        public readonly Dictionary<string, MovedArray> Arrays = new Dictionary<string, MovedArray>();
        public readonly List<Number> Numbers = new List<Number>();
        public readonly List<Reference> References = new List<Reference>();
        public readonly List<Reference> CopyReferences = new List<Reference>();
        public readonly List<Call> CopyCalls = new List<Call>();
        public readonly List<uint> Callers = new List<uint>();

        public static EngineTable Load()
        {
            using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("engine.txt"))
            using (var reader = new StreamReader(stream))
                return Parse(reader);
        }

        private static EngineTable Parse(TextReader reader)
        {
            var table = new EngineTable();
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                if (line.Length == 0 || line[0] == '#') continue;
                var part = line.Split(' ');
                switch (part[0])
                {
                    case "version": table.Version = line.Substring(8); break;
                    case "timestamp": table.Timestamp = Hex(part[1]); break;
                    case "base": table.Base = ulong.Parse(part[1], NumberStyles.HexNumber, CultureInfo.InvariantCulture); break;
                    case "capacity": table.Capacity = Hex(part[1]); break;
                    case "next": table.Next = Hex(part[1]); break;
                    case "array": table.Arrays.Add(part[1], new MovedArray { Address = Hex(part[2]), EntrySize = Hex(part[3]) }); break;
                    case "number": table.Numbers.Add(new Number { At = Hex(part[1]), Old = Hex(part[2]), New = Hex(part[3]) }); break;
                    case "ref": table.References.Add(ParseReference(part)); break;
                    case "copyref": table.CopyReferences.Add(ParseReference(part)); break;
                    case "copy": table.CopyStart = Hex(part[1]); table.CopyLength = Hex(part[2]); break;
                    case "copycall": table.CopyCalls.Add(new Call { At = Hex(part[1]), Target = Hex(part[2]) }); break;
                    case "caller": table.Callers.Add(Hex(part[1])); break;
                    default: throw new InvalidDataException("Unknown line in the engine table: " + line);
                }
            }
            return table;
        }

        private static Reference ParseReference(string[] part)
        {
            return new Reference { At = Hex(part[1]), Array = part[2], Offset = Hex(part[3]), From = Hex(part[4]), Divide = Hex(part[5]) };
        }

        private static uint Hex(string text)
        {
            return uint.Parse(text, NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        }
    }
}

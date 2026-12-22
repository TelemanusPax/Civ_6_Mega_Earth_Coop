using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Xml.Linq;

namespace MegaEarthCoop
{
    /// <summary>
    /// Writes the art file of the unit mod: the game's own entries for each unit, with the sizes, numbers and
    /// formations of UnitSizes.txt. Made on each PC, so it always fits the installed version of the game.
    /// </summary>
    internal sealed class UnitArt
    {
        private readonly XElement source; // the file that gives the result its version number
        private readonly Dictionary<string, XElement> units = new Dictionary<string, XElement>();
        private readonly Dictionary<string, XElement> formations = new Dictionary<string, XElement>();

        private UnitArt(string gameFolder)
        {
            source = Read(Path.Combine(gameFolder, "Base", "ArtDefs", "Units.artdef"));
            var packs = Directory.GetDirectories(Path.Combine(gameFolder, "DLC"))
                .Where(folder => !folder.EndsWith("Scenario", StringComparison.Ordinal) && Path.GetFileName(folder) != "ScoutCat")
                .OrderBy(folder => folder, StringComparer.Ordinal)
                .Select(folder => Path.Combine(folder, "ArtDefs", "Units.artdef"))
                .Where(File.Exists);
            foreach (var file in new[] { source }.Concat(packs.Select(Read)))
            {
                Collect(file, "Units", units);
                Collect(file, "UnitFormationTypes", formations);
            }
        }

        public static void Write(string gameFolder, string table, string output)
        {
            var result = new UnitArt(gameFolder).Apply(File.ReadAllLines(table));
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            File.WriteAllText(output, "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n" + result + "\n", new UTF8Encoding(false));
        }

        private XElement Apply(IEnumerable<string> table)
        {
            var newFormations = new List<XElement>();
            var newUnits = new List<XElement>();
            foreach (var line in table)
            {
                var words = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (words.Length == 0 || words[0].StartsWith("#")) continue;
                try
                {
                    if (words[0] == "formation") newFormations.Add(Formation(words));
                    else if (words[0] == "unit" && words.Length > 3 && words[2] == "like")
                    {
                        // A unit of the mods, drawn like a unit of the game with figures of its own.
                        if (units.ContainsKey(words[3])) newUnits.Add(Unit(new[] { words[3] }.Concat(words.Skip(4)).Prepend("unit").ToArray(), words[1]));
                    }
                    else if (words[0] == "unit") { if (units.ContainsKey(words[1])) newUnits.Add(Unit(words)); }
                    else throw new FormatException("Unknown word " + words[0]);
                }
                catch (Exception error)
                {
                    throw new InvalidDataException("Unit table, line \"" + line.Trim() + "\": " + error.Message, error);
                }
            }
            return new XElement(source.Name, source.Element("m_Version"), source.Element("m_TemplateName"),
                new XElement("m_RootCollections", Collection("Units", newUnits), Collection("UnitFormationTypes", newFormations)));
        }

        // formation <name> [like <existing formation>] <value>=<number> ...
        private XElement Formation(string[] words)
        {
            bool isNew = words.Length > 3 && words[2] == "like";
            var formation = new XElement(formations[words[isNew ? 3 : 1]]);
            SetText(formation.Element("m_Name"), words[1]);
            foreach (var change in words.Skip(isNew ? 4 : 2))
            {
                var pair = change.Split('=');
                var value = Value(formation, pair[0] == "Layout" ? "Type" : pair[0]);
                if (value.Element("m_fValue") != null) value.Element("m_fValue").Value = Decimal(pair[1]);
                else if (value.Element("m_nValue") != null) value.Element("m_nValue").Value = int.Parse(pair[1], CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture);
                else if (value.Element("m_bValue") != null) value.Element("m_bValue").Value = bool.Parse(pair[1]) ? "true" : "false";
                else SetText(value.Element("m_ElementName"), pair[1]);
            }
            return formation;
        }

        /// <summary>
        /// The game makes room for at most this many figures per unit and writes any further figure past the end
        /// of that memory, which crashes the game later. CivilizationVI.exe 1.0.12.74 at 140637100.
        /// </summary>
        public const int MaxFigures = 16;

        // unit <unit> <formation> <figure>*<how many>@<size> ...
        // unit <new unit> like <unit> <formation> <figure>*<how many>@<size> ...
        private XElement Unit(string[] words, string newName = null)
        {
            var unit = new XElement(units[words[1]]);
            if (newName != null) SetText(unit.Element("m_Name"), newName);
            SetText(Value(unit, "Formation").Element("m_ElementName"), words[2]);

            var members = unit.Element("m_ChildCollections").Elements("Element").Single(c => Text(c.Element("m_CollectionName")) == "Members");
            var old = members.Elements("Element").ToList();
            var figures = new List<XElement>();
            int total = 0;
            foreach (var word in words.Skip(3))
            {
                var parts = word.Split('*', '@');
                // The game merges the figures of a unit by entry name: an entry with a new name is added to the game's
                // figures instead of replacing them. So the game's own entry for this kind of figure keeps its name.
                var own = old.FirstOrDefault(m => Text(Value(m, "Type").Element("m_ElementName")) == parts[0]
                    && figures.All(f => Text(f.Element("m_Name")) != Text(m.Element("m_Name"))));
                var figure = new XElement(own ?? old[0]);
                if (own == null) SetText(figure.Element("m_Name"), "MegaEarth" + (figures.Count + 1));
                SetText(Value(figure, "Type").Element("m_ElementName"), parts[0]);
                int count = int.Parse(parts[1], CultureInfo.InvariantCulture);
                total += count;
                Value(figure, "Count").Element("m_nValue").Value = count.ToString(CultureInfo.InvariantCulture);
                Value(figure, "Scale").Element("m_fValue").Value = Decimal(parts[2]);
                figures.Add(figure);
            }
            if (total > MaxFigures)
                throw new FormatException(words[1] + " has " + total + " figures, the game can show at most " + MaxFigures);
            foreach (var member in old) member.Remove();
            members.Add(figures);
            // And the game's other figures of this unit are dropped, not kept next to ours.
            members.Element("m_ReplaceMergedCollectionElements").Value = "true";
            return unit;
        }

        private static XElement Read(string path)
        {
            // Some packs write the names with two colons, which are not valid in XML.
            return XElement.Parse(File.ReadAllText(path).Replace("AssetObjects::", "AssetObjects.."));
        }

        private static void Collect(XElement file, string collection, Dictionary<string, XElement> into)
        {
            foreach (var group in file.Element("m_RootCollections").Elements("Element").Where(c => Text(c.Element("m_CollectionName")) == collection))
                foreach (var entry in group.Elements("Element"))
                    into[Text(entry.Element("m_Name"))] = entry;
        }

        private static XElement Collection(string name, IEnumerable<XElement> entries)
        {
            return new XElement("Element", new XElement("m_CollectionName", new XAttribute("text", name)),
                new XElement("m_ReplaceMergedCollectionElements", "false"), entries);
        }

        private static XElement Value(XElement entry, string parameter)
        {
            return entry.Element("m_Fields").Element("m_Values").Elements("Element").Single(v => Text(v.Element("m_ParamName")) == parameter);
        }

        private static string Text(XElement element) { return (string)element.Attribute("text"); }

        private static void SetText(XElement element, string text) { element.SetAttributeValue("text", text); }

        private static string Decimal(string number)
        {
            return double.Parse(number, CultureInfo.InvariantCulture).ToString("0.000000", CultureInfo.InvariantCulture);
        }
    }
}

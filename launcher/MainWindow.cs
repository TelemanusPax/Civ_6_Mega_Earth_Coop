using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace MegaEarthCoop
{
    /// <summary>The launcher's window: host or join, the settings of the game, and what is going on.</summary>
    internal sealed class MainWindow : Form
    {
        private const string NewGame = "New game";
        private const int Space = 20;
        private static readonly string[] Eras = { "Ancient", "Classical", "Medieval", "Renaissance", "Industrial", "Modern", "Atomic", "Information" };

        private readonly Settings settings = Settings.Load();
        private readonly RadioButton host, join;
        private readonly TextBox room;
        private readonly Control hostSettings, newGameSettings;
        private readonly ComboBox savedGame, difficulty, speed, startEra, lastEra;
        private readonly NumericUpDown cityStates;
        private readonly CheckBox sameTeam, noTurnLimit, longEras, fastMovement, noUpkeep, noLoyalty, removableDistricts, tripleBuilders, resourceDistricts,
            unitCosts, militia, tripleAmenities, longerRange, widerSight;
        private readonly Button start;
        private readonly Label status;

        private Pack pack;
        private bool isBusy;

        public MainWindow(string packFolder)
        {
            Text = "Mega Earth Co-op";
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            Font = new Font("Segoe UI", 10);
            AutoScaleMode = AutoScaleMode.Font;
            AutoSize = true;
            AutoSizeMode = AutoSizeMode.GrowAndShrink;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.White;
            Padding = new Padding(0, 0, Space, Space);

            host = Choice("Host", !settings.Join);
            join = Choice("Join", settings.Join);
            room = new TextBox { Text = settings.Room, MaxLength = 30, Width = 220 };

            savedGame = List(320, "", new[] { Item(NewGame, "") });
            cityStates = Number(settings.CityStates, 0, 24);
            difficulty = List(160, settings.AIDifficulty, new[] { "Settler", "Chieftain", "Warlord", "Prince", "King", "Emperor", "Immortal", "Deity" }
                .Select(name => Item(name, "DIFFICULTY_" + name.ToUpperInvariant())));
            speed = List(160, settings.GameSpeed, new[] { "Online", "Quick", "Standard", "Epic", "Marathon" }
                .Select(name => Item(name, "GAMESPEED_" + name.ToUpperInvariant())));
            startEra = List(160, settings.StartEra, Eras.Select(name => Item(name, "ERA_" + name.ToUpperInvariant())));
            lastEra = List(160, settings.LastEra.ToString(), new[] { Item("No limit", "0") }
                .Concat(Eras.Skip(1).Select((name, i) => Item(name, (i + 2).ToString()))));
            sameTeam = Switch("You and your friend in one team", settings.SameTeam);
            noTurnLimit = Switch("No turn limit", settings.NoTurnLimit);
            longEras = Switch("Longer eras", settings.LongEras);
            fastMovement = Switch("Faster units", settings.FastMovement);
            noUpkeep = Switch("No upkeep costs", settings.NoUpkeep);
            noLoyalty = Switch("No loyalty", settings.NoLoyalty);
            removableDistricts = Switch("Districts can be removed", settings.RemovableDistricts);
            tripleBuilders = Switch("Triple builder and engineer charges", settings.TripleBuilders);
            resourceDistricts = Switch("Districts on strategic resources", settings.ResourceDistricts);
            unitCosts = Switch("Every military unit costs resources", settings.UnitCosts);
            militia = Switch("Militia when out of resources", settings.Militia);
            militia.Enabled = unitCosts.Checked;
            unitCosts.CheckedChanged += (sender, e) => militia.Enabled = unitCosts.Checked;
            tripleAmenities = Switch("Triple amenities", settings.TripleAmenities);
            longerRange = Switch("Siege units +1 range", settings.LongerRange);
            widerSight = Switch("Units and territory +1 sight", settings.WiderSight);

            newGameSettings = Table(
                Row("Civilizations", Note("28 in every game. To play one of them, choose Swap on its row in the lobby.")),
                Row("AI difficulty", difficulty, Note("City-states", 80), cityStates),
                Row("Game speed", speed, noTurnLimit),
                Row("Start era", startEra, Note("Last era", 80), lastEra),
                Row("Teams", sameTeam),
                Row("Rules", longEras, fastMovement, noUpkeep),
                Row("", noLoyalty, removableDistricts),
                Row("", tripleBuilders, resourceDistricts),
                Row("", unitCosts, militia),
                Row("", tripleAmenities, longerRange),
                Row("", widerSight));
            hostSettings = Table(Row("Game", savedGame), newGameSettings);
            start = new Button { Text = "Start Civilization VI", AutoSize = true, Padding = new Padding(16, 6, 16, 6), Margin = new Padding(0, 16, 0, 12), Anchor = AnchorStyles.None };
            status = new Label { AutoSize = true, MaximumSize = new Size(640, 0), MinimumSize = new Size(640, 76) };

            var title = new Label { Text = "Mega Earth Co-op", Font = new Font("Segoe UI", 18), ForeColor = Color.MidnightBlue, AutoSize = true, Margin = new Padding(0, 0, 0, 12) };
            var content = Table(title, Row("", host, join), Row("Room", room, Note("the same name on both PCs")), hostSettings, start, status);
            content.Location = new Point(Space, Space);
            Controls.Add(content);

            host.CheckedChanged += (sender, e) => ShowSettings();
            savedGame.SelectedIndexChanged += (sender, e) => ShowSettings();
            // The last era cannot come before the start era: changing one moves the other along.
            // Both lists hold the eras in order, the last era from Classical on, after "No limit".
            startEra.SelectedIndexChanged += (sender, e) =>
            {
                if (lastEra.SelectedIndex > 0 && lastEra.SelectedIndex < startEra.SelectedIndex) lastEra.SelectedIndex = startEra.SelectedIndex;
            };
            lastEra.SelectedIndexChanged += (sender, e) =>
            {
                if (lastEra.SelectedIndex > 0 && lastEra.SelectedIndex < startEra.SelectedIndex) startEra.SelectedIndex = lastEra.SelectedIndex;
            };
            start.Click += OnStart;
            Shown += (sender, e) => Prepare(packFolder);
            FormClosing += OnClosing;
            ListSavedGames();
            ShowSettings();
        }

        // --------------------------------------------------------------- what the buttons do

        private async void Prepare(string packFolder)
        {
            bool isReplaced = false;
            await Run(() =>
            {
                if (!GameRun.IsRunning())
                {
                    // Left over if the PC was switched off during a game
                    LobbyZone.Restore(settings);
                    ModInstaller.Remove(GameInstall.Mods);
                }
                ShowStatus("Looking for a new version ...");
                var newest = packFolder != null ? Pack.FromFolder(packFolder) : Pack.Download(ShowStatus);
                isReplaced = packFolder == null && !Program.WasJustUpdated && Pack.UpdateLauncher();
                if (isReplaced) return;
                pack = newest;
                ShowStatus("Ready. Version " + pack.Version + ".");
            });
            if (isReplaced) Close(); // the new launcher takes over
        }

        private async void OnStart(object sender, EventArgs e)
        {
            ReadSettings();
            await Run(Play);
            ListSavedGames();
            if (!Visible) Close();
        }

        private void Play()
        {
            if (GameRun.IsRunning()) throw new InvalidOperationException("Civilization VI is already running. Close it and start again.");
            var folder = GameInstall.Find();
            if (folder == null) throw new FileNotFoundException("Civilization VI was not found. It has to be installed with Steam.");
            if (pack == null) pack = Pack.Download(ShowStatus); // there was no internet when the window opened
            GameRun.WaitForSteam(ShowStatus);
            ShowStatus("Installing the mods ...");
            ModInstaller.Install(pack.Mods, folder, GameInstall.Mods);
            try
            {
                Ticket.Write(GameInstall.Mods, settings, pack.Version);
                LobbyZone.Set(settings);
                ShowStatus("Starting Civilization VI. The main menu takes about a minute ...");
                using (var game = GameRun.Start(folder))
                {
                    try
                    {
                        EnginePatch.Apply(game, TimeSpan.FromSeconds(60));
                        GameRun.Follow(game, OnReport);
                    }
                    catch (Exception error) when (!(error is IOException))
                    {
                        // Without these changes the map would freeze the game, or the two PCs would play by different rules.
                        if (!game.HasExited) game.Kill();
                        throw;
                    }
                }
            }
            finally
            {
                LobbyZone.Restore(settings);
                try
                {
                    // Only once the game has closed; otherwise the next start of the launcher does it.
                    if (!GameRun.IsRunning()) ModInstaller.Remove(GameInstall.Mods);
                    else Ticket.Clear(GameInstall.Mods);
                }
                catch (IOException)
                {
                    Ticket.Clear(GameInstall.Mods); // a file is still in use; the next start removes the mods
                }
            }
            ShowStatus("The game has ended. To continue it later, choose the saved game above.");
        }

        private void OnReport(string kind, string text)
        {
            if (kind == "STATUS") ShowStatus(text);
            else if (kind == "ERROR") ShowStatus(text, true);
            else ShowStatus("The lobby is open. Choose your civilization and press Ready.\n"
                + "Loading this map takes 6 to 8 minutes. The game can look frozen during that time, so just let it work. You can close this window.");
        }

        /// <summary>Does something slow without blocking the window.</summary>
        private async Task Run(Action action)
        {
            isBusy = true;
            SetEnabled(false);
            try
            {
                await Task.Run(action);
            }
            catch (Exception error)
            {
                ShowStatus(error.Message, true);
            }
            isBusy = false;
            SetEnabled(true);
        }

        private void OnClosing(object sender, FormClosingEventArgs e)
        {
            // The files have to be tidied up after the game, so the program waits for that in the background.
            if (!isBusy || e.CloseReason != CloseReason.UserClosing || !GameRun.IsRunning()) return;
            e.Cancel = true;
            Hide();
        }

        // --------------------------------------------------------------- settings

        private void ReadSettings()
        {
            settings.Join = join.Checked;
            settings.Room = room.Text = CleanRoom(room.Text);
            settings.SavedGame = Value(savedGame);
            settings.CityStates = (int)cityStates.Value;
            settings.AIDifficulty = Value(difficulty);
            settings.GameSpeed = Value(speed);
            settings.StartEra = Value(startEra);
            settings.LastEra = int.Parse(Value(lastEra));
            settings.SameTeam = sameTeam.Checked;
            settings.NoTurnLimit = noTurnLimit.Checked;
            settings.LongEras = longEras.Checked;
            settings.FastMovement = fastMovement.Checked;
            settings.NoUpkeep = noUpkeep.Checked;
            settings.TripleBuilders = tripleBuilders.Checked;
            settings.ResourceDistricts = resourceDistricts.Checked;
            settings.UnitCosts = unitCosts.Checked;
            settings.Militia = militia.Checked;
            settings.TripleAmenities = tripleAmenities.Checked;
            settings.LongerRange = longerRange.Checked;
            settings.WiderSight = widerSight.Checked;
            settings.NoLoyalty = noLoyalty.Checked;
            settings.RemovableDistricts = removableDistricts.Checked;
            settings.Save();
        }

        // The name is shown in the game, where brackets have a special meaning.
        private static string CleanRoom(string text)
        {
            var clean = new string(text.Where(c => char.IsLetterOrDigit(c) || c == ' ' || c == '-' || c == '_').ToArray()).Trim();
            return clean.Length > 0 ? clean : new Settings().Room;
        }

        private void ListSavedGames()
        {
            var files = new[] { GameInstall.MultiplayerSaves, Path.Combine(GameInstall.MultiplayerSaves, "auto") }.Where(Directory.Exists)
                .SelectMany(folder => new DirectoryInfo(folder).GetFiles("*.Civ6Save")).OrderByDescending(file => file.LastWriteTime).Take(30);
            savedGame.Items.Clear();
            savedGame.Items.Add(Item(NewGame, ""));
            foreach (var file in files)
            {
                var name = Path.GetFileNameWithoutExtension(file.Name);
                savedGame.Items.Add(Item("Continue " + name + "  (" + file.LastWriteTime.ToString("g") + ")", name));
            }
            savedGame.SelectedIndex = 0;
        }

        private void ShowSettings()
        {
            hostSettings.Visible = host.Checked;
            newGameSettings.Visible = Value(savedGame).Length == 0;
        }

        private void SetEnabled(bool enabled)
        {
            foreach (var control in new Control[] { host, join, room, hostSettings, start }) control.Enabled = enabled;
        }

        private void ShowStatus(string text) { ShowStatus(text, false); }

        private void ShowStatus(string text, bool isError)
        {
            if (InvokeRequired)
            {
                BeginInvoke((Action)(() => ShowStatus(text, isError)));
                return;
            }
            status.ForeColor = isError ? Color.Firebrick : ForeColor;
            status.Text = text;
            if (isError && !Visible) Show();
        }

        // --------------------------------------------------------------- building blocks

        private static KeyValuePair<string, string> Item(string text, string value) { return new KeyValuePair<string, string>(text, value); }

        private static string Value(ComboBox list) { return ((KeyValuePair<string, string>)list.SelectedItem).Value; }

        private static ComboBox List(int width, string selected, IEnumerable<KeyValuePair<string, string>> items)
        {
            var list = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = width, DisplayMember = "Key" };
            foreach (var item in items) list.Items.Add(item);
            list.SelectedIndex = Math.Max(0, list.Items.Cast<KeyValuePair<string, string>>().ToList().FindIndex(item => item.Value == selected));
            return list;
        }

        private static RadioButton Choice(string text, bool isChosen)
        {
            var button = new RadioButton
            {
                Text = text, Appearance = Appearance.Button, FlatStyle = FlatStyle.Flat, TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(160, 44), Font = new Font("Segoe UI", 13)
            };
            button.CheckedChanged += (sender, e) =>
            {
                button.BackColor = button.Checked ? Color.MidnightBlue : Color.White;
                button.ForeColor = button.Checked ? Color.White : Color.Black;
            };
            button.Checked = isChosen;
            return button;
        }

        private static NumericUpDown Number(int value, int minimum, int maximum)
        {
            return new NumericUpDown { Minimum = minimum, Maximum = maximum, Value = Math.Min(Math.Max(value, minimum), maximum), Width = 160 };
        }

        private static CheckBox Switch(string text, bool isOn) { return new CheckBox { Text = text, Checked = isOn, AutoSize = true }; }

        private static Label Note(string text) { return new Label { Text = text, AutoSize = true, Anchor = AnchorStyles.Left }; }

        private static Label Note(string text, int width) { return new Label { Text = text, Width = width, Anchor = AnchorStyles.Left }; }

        private static Control Row(string label, params Control[] controls)
        {
            var row = new FlowLayoutPanel { AutoSize = true, WrapContents = false, Margin = new Padding(0, 2, 0, 2) };
            row.Controls.Add(new Label { Text = label, Width = 110, Anchor = AnchorStyles.Left });
            foreach (var control in controls)
            {
                control.Margin = new Padding(0, 2, 16, 4);
                if (!(control is RadioButton)) control.Anchor = AnchorStyles.Left;
                row.Controls.Add(control);
            }
            return row;
        }

        private static Control Table(params Control[] rows)
        {
            var table = new TableLayoutPanel { AutoSize = true, ColumnCount = 1, Margin = new Padding(0) };
            foreach (var row in rows) table.Controls.Add(row);
            return table;
        }
    }
}

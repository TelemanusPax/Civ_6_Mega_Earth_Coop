using System;
using System.Diagnostics;
using System.Globalization;
using System.Threading;
using System.Windows.Forms;

namespace MegaEarthCoop
{
    internal static class Program
    {
        /// <summary>This program was started by an older one that replaced itself.</summary>
        public static bool WasJustUpdated { get; private set; }

        [STAThread]
        private static int Main(string[] args)
        {
            string packFolder = null;
            if (args.Length == 1 && args[0] == Pack.UpdatedSwitch) WasJustUpdated = true;
            else if (args.Length == 2 && args[0] == "--pack") packFolder = args[1];
            else if (args.Length > 0) return RunTool(args);

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using (var single = new Mutex(false, "MegaEarthCoop"))
            {
                if (!single.WaitOne(WasJustUpdated ? 10000 : 0))
                {
                    MessageBox.Show("The launcher is already open, or Civilization VI is still running.", "Mega Earth Co-op");
                    return 0;
                }
                Application.Run(new MainWindow(packFolder));
            }
            return 0;
        }

        /// <summary>For development. tools/dev_run.py uses these, so that tests run the same code as players do.</summary>
        private static int RunTool(string[] args)
        {
            try
            {
                if (args[0] == "--patch" && args.Length == 2)
                {
                    using (var game = Process.GetProcessById(int.Parse(args[1], CultureInfo.InvariantCulture)))
                        Console.WriteLine(EnginePatch.Apply(game, TimeSpan.FromSeconds(60)));
                }
                else if (args[0] == "--patch-running" && args.Length == 2)
                {
                    using (var game = Process.GetProcessById(int.Parse(args[1], CultureInfo.InvariantCulture)))
                    {
                        var patches = RunningPatch.For(game);
                        while (!game.WaitForExit(1000))
                        {
                            foreach (var patch in patches)
                            {
                                var line = patch.Update();
                                if (line != null) Console.WriteLine(line);
                            }
                        }
                    }
                }
                else if (args[0] == "--install" && args.Length == 3)
                {
                    ModInstaller.Install(args[1], GameInstall.Find(), args[2]);
                    Console.WriteLine("Installed the mods in " + args[2]);
                }
                else if (args[0] == "--remove" && args.Length == 2)
                {
                    Console.WriteLine("Removed " + ModInstaller.Remove(args[1]) + " mods from " + args[1]);
                }
                else throw new ArgumentException("Usage: --patch <process id> | --patch-running <process id> | --install <folder with the mods> <Mods folder> | --remove <Mods folder> | --pack <folder with the mods>");
                return 0;
            }
            catch (Exception error)
            {
                Console.WriteLine(error);
                return 1;
            }
        }
    }
}

using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;

namespace MegaEarthCoop
{
    /// <summary>The mods and the newest launcher, downloaded from GitHub and kept on this PC.</summary>
    internal sealed class Pack
    {
        public const string UpdatedSwitch = "--updated";
        private const string Address = "https://codeload.github.com/TelemanusPax/Civ_6_Mega_Earth_Coop/zip/refs/heads/main";
        private const string LauncherName = "MegaEarthCoop.exe";

        private static readonly string Archive = Path.Combine(Settings.Folder, "pack.zip");
        private static readonly string ArchiveTag = Path.Combine(Settings.Folder, "pack.etag");
        private static readonly string Folder = Path.Combine(Settings.Folder, "pack");

        public readonly string Mods;

        /// <summary>The same on both PCs if, and only if, the mods are the same.</summary>
        public readonly string Version;

        private Pack(string mods, string version)
        {
            Mods = mods;
            Version = version;
        }

        /// <summary>Downloads the files if there are new ones. Without internet the last ones are used again.</summary>
        public static Pack Download(Action<string> status)
        {
            Directory.CreateDirectory(Settings.Folder);
            try
            {
                Fetch(status);
            }
            catch (WebException error)
            {
                if (!File.Exists(Archive))
                    throw new IOException("The mods could not be downloaded (" + error.Message + "). Check your internet connection and press Start again.", error);
                status("GitHub cannot be reached, so the files of the last start are used.");
            }
            return Unpack();
        }

        /// <summary>For development: use a folder with mods as it is.</summary>
        public static Pack FromFolder(string mods)
        {
            return new Pack(mods, "dev");
        }

        private static void Fetch(Action<string> status)
        {
            var request = (HttpWebRequest)WebRequest.Create(Address);
            request.UserAgent = "MegaEarthCoop";
            request.Timeout = 20000;
            if (File.Exists(Archive) && File.Exists(ArchiveTag)) request.Headers[HttpRequestHeader.IfNoneMatch] = File.ReadAllText(ArchiveTag);
            try
            {
                using (var response = request.GetResponse())
                {
                    status("Downloading the newest version ...");
                    var partial = Archive + ".part";
                    using (var from = response.GetResponseStream())
                    using (var to = File.Create(partial)) from.CopyTo(to);
                    File.Delete(ArchiveTag);
                    File.Delete(Archive);
                    File.Move(partial, Archive);
                    File.WriteAllText(ArchiveTag, response.Headers[HttpResponseHeader.ETag] ?? "");
                }
            }
            catch (WebException error) when ((error.Response as HttpWebResponse)?.StatusCode == HttpStatusCode.NotModified)
            {
            }
        }

        private static Pack Unpack()
        {
            if (Directory.Exists(Folder)) Directory.Delete(Folder, true);
            using (var zip = new ZipArchive(File.OpenRead(Archive)))
            using (var hash = new SHA256Managed())
            {
                foreach (var entry in zip.Entries.OrderBy(e => e.FullName, StringComparer.Ordinal))
                {
                    var path = entry.FullName.Substring(entry.FullName.IndexOf('/') + 1); // without the name of the repository
                    bool isMod = path.StartsWith("mods/", StringComparison.Ordinal);
                    if (path.EndsWith("/", StringComparison.Ordinal) || !isMod && path != LauncherName) continue;

                    var target = Path.GetFullPath(Path.Combine(Folder, path));
                    if (!target.StartsWith(Folder + Path.DirectorySeparatorChar, StringComparison.Ordinal))
                        throw new InvalidDataException("The download contains a wrong path: " + path);
                    var content = new MemoryStream();
                    using (var stream = entry.Open()) stream.CopyTo(content);
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    File.WriteAllBytes(target, content.ToArray());
                    if (!isMod) continue;
                    var name = Encoding.UTF8.GetBytes(path + "\n" + content.Length + "\n");
                    hash.TransformBlock(name, 0, name.Length, null, 0);
                    hash.TransformBlock(content.ToArray(), 0, (int)content.Length, null, 0);
                }
                hash.TransformFinalBlock(new byte[0], 0, 0);
                return new Pack(Path.Combine(Folder, "mods"), BitConverter.ToString(hash.Hash, 0, 4).Replace("-", "").ToLowerInvariant());
            }
        }

        /// <summary>Replaces this program if the download has a different one. Returns true if the new one was started.</summary>
        public static bool UpdateLauncher()
        {
            string current = Process.GetCurrentProcess().MainModule.FileName, old = current + ".old", newest = Path.Combine(Folder, LauncherName);
            File.Delete(old);
            if (!File.Exists(newest) || File.ReadAllBytes(newest).SequenceEqual(File.ReadAllBytes(current))) return false;
            File.Move(current, old); // a running program cannot be overwritten, but it can be renamed
            try
            {
                File.Copy(newest, current);
            }
            catch
            {
                File.Move(old, current);
                throw;
            }
            Process.Start(current, UpdatedSwitch);
            return true;
        }
    }
}

# Create or refresh a Start Menu shortcut whose System.AppUserModel.ID matches the
# AppUserModelID the application declares at runtime (SetCurrentProcessExplicitAppUserModelID).
#
# WHY: a Python app launched through pythonw.exe has no shortcut identity of its own.
# When the user pins the running window, Windows falls back to pinning the raw
# pythonw.exe (no arguments) - the pinned button then cannot relaunch the app.
# Windows only backs a taskbar pin with a shortcut whose AUMID matches the running
# window, so we create exactly that shortcut here.
#
# This file is intentionally ASCII-only: Windows PowerShell 5.1 reads BOM-less .ps1
# files using the ANSI code page, and non-ASCII characters would be mangled. All
# paths/strings (which may contain Chinese characters) arrive as command line
# parameters, which are passed to the host as UTF-16.
#
# WScript.Shell cannot set System.AppUserModel.ID, so the shortcut is built through
# IShellLink + IPropertyStore and the id is verified with a round-trip read.

param(
    [Parameter(Mandatory = $true)][string]$Lnk,
    [Parameter(Mandatory = $true)][string]$Target,
    [string]$Arguments = "",
    [string]$WorkingDir = "",
    [string]$Icon = "",
    [Parameter(Mandatory = $true)][string]$AppId,
    [string]$Description = "Local Language Reactor",
    [int]$ShowCmd = 1
)

$ErrorActionPreference = "Stop"

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class TaskbarShortcut
{
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    private class CShellLink { }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    private interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszFile, int cch, IntPtr pfd, uint fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszName, int cch);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszDir, int cch);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszArgs, int cch);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszIconPath, int cch, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, uint dwReserved);
        void Resolve(IntPtr hwnd, uint fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    public struct PROPERTYKEY
    {
        public Guid fmtid;
        public uint pid;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PROPVARIANT
    {
        public ushort vt;
        public ushort wReserved1;
        public ushort wReserved2;
        public ushort wReserved3;
        public IntPtr p;
        public IntPtr p2;
    }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    private interface IPropertyStore
    {
        uint GetCount();
        void GetAt(uint iProp, out PROPERTYKEY pkey);
        void GetValue(ref PROPERTYKEY key, out PROPVARIANT pv);
        void SetValue(ref PROPERTYKEY key, ref PROPVARIANT pv);
        void Commit();
    }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("0000010b-0000-0000-C000-000000000046")]
    private interface IPersistFile
    {
        void GetClassID(out Guid pClassID);
        [PreserveSig] int IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, uint dwMode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, [MarshalAs(UnmanagedType.Bool)] bool fRemember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string pszFileName);
        void GetCurFile(out IntPtr ppszFileName);
    }

    [DllImport("ole32.dll")]
    private static extern int PropVariantClear(ref PROPVARIANT pvar);

    public static void Create(string lnk, string target, string args, string workdir,
                              string icon, string description, string appId, int showCmd)
    {
        IShellLinkW link = (IShellLinkW)new CShellLink();
        link.SetPath(target);
        if (!string.IsNullOrEmpty(args)) link.SetArguments(args);
        if (!string.IsNullOrEmpty(workdir)) link.SetWorkingDirectory(workdir);
        if (!string.IsNullOrEmpty(icon)) link.SetIconLocation(icon, 0);
        if (!string.IsNullOrEmpty(description)) link.SetDescription(description);
        link.SetShowCmd(showCmd);

        if (!string.IsNullOrEmpty(appId))
        {
            IPropertyStore store = (IPropertyStore)link;
            // PKEY_AppUserModel_ID = {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}, 5
            PROPERTYKEY key = new PROPERTYKEY();
            key.fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");
            key.pid = 5;

            PROPVARIANT pv = new PROPVARIANT();
            pv.vt = 31; // VT_LPWSTR
            pv.p = Marshal.StringToCoTaskMemUni(appId);
            try
            {
                store.SetValue(ref key, ref pv);
                store.Commit();
            }
            finally
            {
                // PropVariantClear frees the VT_LPWSTR data allocated above.
                PropVariantClear(ref pv);
            }
        }

        ((IPersistFile)link).Save(lnk, true);
        Marshal.ReleaseComObject(link);
    }
}
'@

# Ensure the destination folder exists.
$dir = Split-Path -Parent $Lnk
if ($dir -and -not (Test-Path -LiteralPath $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}

$iconArg = ""
if ($Icon -ne "" -and (Test-Path -LiteralPath $Icon)) { $iconArg = $Icon }

[TaskbarShortcut]::Create($Lnk, $Target, $Arguments, $WorkingDir, $iconArg, $Description, $AppId, $ShowCmd)

# Verify the AppUserModelID really persisted (independent read via the shell).
$shell = New-Object -ComObject Shell.Application
$folder = $shell.Namespace($dir)
$item = if ($folder) { $folder.ParseName((Split-Path -Leaf $Lnk)) } else { $null }
$got = if ($item) { $item.ExtendedProperty("System.AppUserModel.ID") } else { $null }
if ($got -ne $AppId) {
    Write-Error "AppUserModelID mismatch: wrote '$AppId' but read back '$got'"
    exit 2
}

Write-Output "OK:$got"

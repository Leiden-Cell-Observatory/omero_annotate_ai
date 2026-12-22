; The Windows setup: for one user, without administrator rights. It holds uv, the lock
; file and the app's wheel; uv then downloads Python and the packages (install.py).
; Build it with build-windows.ps1. Silent, for a lab, as administrator:
;   OMERO-Annotate-Setup.exe /ALLUSERS /VERYSILENT /SUPPRESSMSGBOXES
;     /COMPONENTS="microsam,cellpose4" [/TORCH=cpu]
; /ALLUSERS puts it in Program Files. In a folder like D:\OMERO Annotate every user of
; the computer could replace the programs the others start.
; Exit code 0 only when everything asked for was installed and passed its test.
; Needs Inno Setup 6.3 or later (x64os, ExecAndLogOutput).

#define App "OMERO Annotate"
#define Python "3.12.13"
#ifndef Version
  #error Give the version: ISCC /DVersion=0.6.1
#endif

[Setup]
AppId={{6D1C1B5E-5B0E-4B0B-9C57-2C6B0F2A7E41}
AppName={#App}
AppVersion={#Version}
AppPublisher=Leiden Cell Observatory
AppPublisherURL=https://github.com/Leiden-Cell-Observatory/omero_annotate_ai
DefaultDirName={autopf}\{#App}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.17763
OutputDir=..\dist
OutputBaseFilename=OMERO-Annotate-Setup
SetupIconFile=stage\icon.ico
UninstallDisplayIcon={app}\setup\icon.ico
UninstallDisplayName={#App}
WizardStyle=modern
Compression=lzma2
SolidCompression=yes

[Messages]
OnlyOnTheseArchitectures={#App} cannot be installed on Windows for ARM or on 32-bit Windows: OMERO's connection library (Ice 3.6) is not made for it.

[Types]
Name: "usual"; Description: "The usual models"
Name: "custom"; Description: "Choose the models"; Flags: iscustom

[Components]
Name: "microsam"; Description: "micro-SAM: outlines the object you click"; Types: usual; ExtraDiskSpaceRequired: 3200000000
Name: "cellpose4"; Description: "Cellpose 4: finds cells and organoids, can be trained"; Types: usual; ExtraDiskSpaceRequired: 2100000000
Name: "cellpose3"; Description: "Cellpose 3: finds cells and nuclei, faster without a graphics card"; ExtraDiskSpaceRequired: 1500000000
Name: "stardist"; Description: "StarDist: finds round nuclei"; ExtraDiskSpaceRequired: 2000000000

[Tasks]
Name: "desktop"; Description: "Put {#App} on the desktop"; Flags: unchecked

[InstallDelete]
Type: files; Name: "{app}\setup\omero_annotate_ai-*.whl"

[Files]
Source: "stage\*"; DestDir: "{app}\setup"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#App}"; Filename: "{app}\app\Scripts\omero-annotate.exe"; IconFilename: "{app}\setup\icon.ico"
Name: "{autodesktop}\{#App}"; Filename: "{app}\app\Scripts\omero-annotate.exe"; IconFilename: "{app}\setup\icon.ico"; Tasks: desktop

[Run]
Filename: "{app}\app\Scripts\omero-annotate.exe"; Description: "Start {#App}"; Flags: nowait postinstall skipifsilent; Check: Installed

; PrepareToInstall refuses a folder in which one of these is of something else.
[UninstallDelete]
Type: filesandordirs; Name: "{app}\envs"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\weights"
Type: filesandordirs; Name: "{app}\cache"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\setup"
Type: files; Name: "{app}\install.log"
Type: dirifempty; Name: "{app}"

[Code]
var
  LastLine: String;
  Failure: Integer;

function Installed: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\app\installed.json'));
end;

function Occupied(const Name: String): String;
begin
  Result := '';
  if DirExists(ExpandConstant('{app}') + '\' + Name) then
    Result := ' ' + Name;
end;

{ Uninstalling removes these folders, so they must not be of something else. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Found: String;
begin
  Result := '';
  if FileExists(ExpandConstant('{app}\setup\uv.lock')) then
    exit;
  Found := Occupied('app') + Occupied('envs') + Occupied('weights') +
    Occupied('cache') + Occupied('python') + Occupied('setup');
  if Found <> '' then
    Result := ExpandConstant('{app}') + ' already has folders of something else:' +
      Found + '. Choose another folder.';
end;

{ Each line install.py prints is a sentence for the user. }
procedure ShowLine(const S: String; const Error, FirstLine: Boolean);
begin
  if (not Error) and (Trim(S) <> '') then
  begin
    LastLine := Trim(S);
    WizardForm.StatusLabel.Caption := LastLine;
    WizardForm.StatusLabel.Update;
  end;
end;

function Run(const Filename, Params: String): Integer;
begin
  if not ExecAndLogOutput(Filename, Params, ExpandConstant('{app}'), SW_HIDE,
    ewWaitUntilTerminated, Result, @ShowLine) then
    Result := 1;
end;

procedure InstallEverything;
var
  Models: String;
begin
  WizardForm.FilenameLabel.Caption :=
    'This downloads a few GB and takes 5 to 30 minutes.';
  WizardForm.ProgressGauge.Style := npbstMarquee;
  WizardForm.StatusLabel.Caption := 'Downloading Python';
  LastLine := 'Python could not be downloaded. Check the network (behind a proxy, set ' +
    'HTTPS_PROXY) and start the setup again.';
  Failure := Run(ExpandConstant('{app}\setup\uv.exe'),
    ExpandConstant('python install --no-bin --no-registry --system-certs ' +
      '--install-dir "{app}\python" --cache-dir "{app}\cache" {#Python}'));
  if Failure = 0 then
  begin
    Models := WizardSelectedComponents(False);
    if Models = '' then
      Models := 'none';
    Failure := Run(
      ExpandConstant('{app}\python\cpython-{#Python}-windows-x86_64-none\python.exe'),
      ExpandConstant('"{app}\setup\install.py" --target "{app}" ' +
        '--torch {param:torch|auto} --models "') + Models + '"');
  end;
  WizardForm.ProgressGauge.Style := npbstNormal;
  if Failure <> 0 then
    SuppressibleMsgBox(LastLine, mbError, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    InstallEverything;
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := Failure;
end;

{ A folder with a running program cannot be renamed. }
function InUse: Boolean;
var
  Folder: String;
begin
  Folder := ExpandConstant('{app}\app');
  Result := DirExists(Folder) and not RenameFile(Folder, Folder + '-check');
  if not Result then
    RenameFile(Folder + '-check', Folder);
end;

function InitializeUninstall: Boolean;
begin
  Result := not InUse;
  if not Result then
    SuppressibleMsgBox('Close {#App} first, then uninstall it.', mbError, MB_OK, IDOK);
end;

{ [UninstallDelete] leaves paths of over 260 characters, and TensorFlow has them. }
procedure DeleteLongPaths(const Folder: String);
var
  Code: Integer;
begin
  Exec(ExpandConstant('{cmd}'),
    ExpandConstant('/c rd /s /q "\\?\{app}\' + Folder + '"'),
    '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Sets: String;
begin
  if CurUninstallStep = usUninstall then
  begin
    DeleteLongPaths('envs');
    DeleteLongPaths('cache');
  end;
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
  begin
    Sets := GetEnv('OMERO_ANNOTATE_AI_HOME');
    if Sets = '' then
      Sets := GetEnv('USERPROFILE') + '\omero_annotate_ai';
    MsgBox('{#App} is removed. Your training sets are kept, in ' + Sets + '.',
      mbInformation, MB_OK);
  end;
end;

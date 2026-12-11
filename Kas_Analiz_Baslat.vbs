Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = scriptDir

venvPythonW = fso.BuildPath(scriptDir, "venv\Scripts\pythonw.exe")
appScript = fso.BuildPath(scriptDir, "kas_analiz_arayuzu.py")

If fso.FileExists(venvPythonW) Then
    shell.Run Chr(34) & venvPythonW & Chr(34) & " " & Chr(34) & appScript & Chr(34), 0, False
Else
    shell.Run "pythonw " & Chr(34) & appScript & Chr(34), 0, False
End If

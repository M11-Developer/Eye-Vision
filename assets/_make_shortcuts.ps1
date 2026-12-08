param([string]$Py,[string]$Main,[string]$Dir,[string]$Ico,[string]$Desk)
$W = New-Object -ComObject WScript.Shell
foreach ($pair in @(@('EYE Easy','--easy'), @('EYE Full','--full'))) {
  $s = $W.CreateShortcut((Join-Path $Desk ($pair[0] + '.lnk')))
  $s.TargetPath = $Py
  $s.Arguments = '"' + $Main + '" ' + $pair[1]
  $s.WorkingDirectory = $Dir
  $s.IconLocation = $Ico + ',0'
  $s.Description = 'EYE Vision Studio 1.0.0'
  $s.Save()
}

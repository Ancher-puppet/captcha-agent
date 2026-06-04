$i = 0
"data/synthetic_easy", "data/synthetic_medium", "data/synthetic_hard" | ForEach-Object {
    Get-ChildItem "$_/images/*.png" | ForEach-Object {
        $num = "{0:D5}" -f $i
        Copy-Item $_.FullName "data/synthetic/images/synthetic_$num.png"
        $label = $_.BaseName + ".txt"
        if (Test-Path "$_/../labels/$label") {
            Copy-Item "$_/../labels/$label" "data/synthetic/labels/synthetic_$num.txt"
        }
        $i++
    }
}
Write-Host "Done: $i images merged"

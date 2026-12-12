$ks = @(3, 5)
$noise_channels = @(0, 64)
$grad_norm_clip_options = @($true, $false)

foreach ($k in $ks) {
    foreach ($cond in $noise_channels) {
        foreach ($clip in $grad_norm_clip_options) {

            $args = @(
                ".\diffusion.py",
                "--directory", "finalUNet3",
                "-e", "1000",
                "-k", "$k",
                "--noise_channels", "$cond"
            )

            if ($clip) {
                $args += "--use_grad_norm_clip"
            }

            Write-Host "`nRunning: python $($args -join ' ')" -ForegroundColor Cyan

            python @args
        }
    }
}

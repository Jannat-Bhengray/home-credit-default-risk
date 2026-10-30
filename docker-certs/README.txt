Optional extra root certificates for the Docker build.

If `docker build` fails with "CERTIFICATE_VERIFY_FAILED" while pip downloads
packages, something between you and PyPI is re-signing HTTPS traffic
(a corporate proxy, or antivirus "HTTPS scanning" such as Avast Web Shield).
Export that product's *public* root certificate in PEM format, save it here
with a .crt extension, and rebuild. Every *.crt file in this folder is added
to the image's trusted CA store. Leave the folder empty otherwise.

Windows PowerShell example (Avast):
  $c = Get-ChildItem Cert:\LocalMachine\Root | ? Subject -match "Avast Web/Mail Shield Root"
  "-----BEGIN CERTIFICATE-----`n" + [Convert]::ToBase64String($c.RawData,'InsertLineBreaks') +
  "`n-----END CERTIFICATE-----" | Set-Content -Encoding ascii docker-certs\avast-root.crt

*.crt files are git-ignored: they are machine-specific.

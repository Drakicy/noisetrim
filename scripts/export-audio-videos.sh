#!/usr/bin/env bash
set -euo pipefail

audio_dir=${1:-target/audio-examples}
fonts=/usr/share/fonts/truetype/dejavu
heading="fontfile=$fonts/DejaVuSans-Bold.ttf:fontsize=31:x=32:y=40"

render_comparison() {
    local fixture=$1 name=$2 title=$3
    before="$audio_dir/$fixture-before.wav"
    after="$audio_dir/$fixture-after.wav"
    before_duration=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$before")

    # Play both clips in order and change the label at the start of the processed clip.
    ffmpeg -hide_banner -loglevel error -nostdin -y -i "$before" -i "$after" \
        -filter_complex_threads 1 -filter_complex "
            [0:a][1:a]concat=n=2:v=0:a=1,asplit=2[audio][scope];
            [scope]showwaves=s=576x84:mode=p2p:rate=25:scale=sqrt:colors=0x9CC8EC,format=rgba[waves];
            color=c=0x18202D:s=640x184:r=25[background];
            [background][waves]overlay=x=32:y=84:shortest=1,
            drawtext=fontfile=$fonts/DejaVuSans.ttf:text='$title':fontsize=17:fontcolor=0xC0C9D6:x=32:y=16,
            drawtext=$heading:text=Before:fontcolor=0xFFD19D:enable='lt(t,$before_duration)',
            drawtext=$heading:text=After:fontcolor=0x91E4C0:enable='gte(t,$before_duration)'[video]
        " \
        -map '[video]' -map '[audio]' -c:v libx264 -threads:v 2 -preset fast -crf 21 \
        -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart "$audio_dir/$name-before-after.mp4"
}

render_comparison p232_005 bus Bus
render_comparison p226_008 cafeteria Cafeteria
render_comparison p226_042 traffic Traffic
if [[ -f "$audio_dir/echo-before.wav" ]]; then
    render_comparison echo echo "Speaker echo and a local reply"
fi

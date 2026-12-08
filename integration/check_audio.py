import subprocess, sys
p = r"C:\Users\user\Downloads\m2-res_1080p.mp4"
r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                    "-show_entries", "stream=codec_name,sample_rate,channels",
                    "-of", "default=nw=1", p], capture_output=True, text=True)
print("AUDIO STREAMS:\n", r.stdout or "NONE FOUND", r.stderr)
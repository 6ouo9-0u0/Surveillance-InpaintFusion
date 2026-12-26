import os
import argparse

CLIP_LEN = 81

def split_sequence(frames_dir, masks_dir, out_base, seq_name):
    frame_files = sorted(os.listdir(frames_dir))
    mask_files = sorted(os.listdir(masks_dir))
    assert len(frame_files) == len(mask_files), f"{seq_name}: 프레임/마스크 개수 불일치 ({len(frame_files)} vs {len(mask_files)})"

    total = len(frame_files)
    idx = 0
    start = 0
    created = []
    while start < total:
        end = min(start + CLIP_LEN, total)
        clip_name = f"{seq_name}_clip{idx:02d}"

        frame_out = os.path.join(out_base, f"{clip_name}_forged_frames")
        mask_out = os.path.join(out_base, f"{clip_name}_forged_masks")
        os.makedirs(frame_out, exist_ok=True)
        os.makedirs(mask_out, exist_ok=True)

        for f in frame_files[start:end]:
            src = os.path.join(frames_dir, f)
            dst = os.path.join(frame_out, f)
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(src), dst)

        for f in mask_files[start:end]:
            src = os.path.join(masks_dir, f)
            dst = os.path.join(mask_out, f)
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(src), dst)

        created.append(clip_name)
        start = end
        idx += 1

    print(f"{seq_name}: {total}프레임 -> {len(created)}개 클립")
    return created

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    split_sequence(args.frames, args.masks, args.out, args.name)

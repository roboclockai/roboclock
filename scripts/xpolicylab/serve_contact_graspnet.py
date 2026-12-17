"""Serve the official NVlabs Contact-GraspNet in its own TensorFlow environment."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import traceback

import numpy as np


def predict(estimator, session, points, target):
    poses, scores, contacts, openings = estimator.predict_scene_grasps(
        session, points, pc_segments={1: points[target]}, local_regions=True, filter_grasps=False
    )
    # Filter by contact on the client using a KD-tree, avoiding the upstream NxM distance matrix.
    if 1 not in poses:
        return []
    return [dict(pose=p.tolist(), score=float(s), contact=c.tolist(), opening=float(w))
            for p, s, c, w in zip(poses[1].reshape(-1, 4, 4), scores[1].reshape(-1),
                                  contacts[1].reshape(-1, 3), openings[1].reshape(-1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8233)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path[:0] = [str(root / "contact_graspnet"), str(root)]
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
    import config_utils
    from contact_grasp_estimator import GraspEstimator

    checkpoint = str(args.checkpoint.resolve())
    estimator = GraspEstimator(config_utils.load_config(checkpoint, batch_size=1, arg_configs=[]))
    estimator.build_network()
    saver = tf.train.Saver(save_relative_paths=True)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    session = tf.Session(config=config)
    estimator.load_weights(session, saver, checkpoint, mode="test")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"loaded": true}')

        def do_POST(self):
            if self.path != "/grasps":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32 * 1024**2:
                    return self.send_error(413)
                # Packed optical XYZ float32 + one float32 foreground flag per point.
                data = np.frombuffer(self.rfile.read(size), dtype="<f4").reshape(-1, 4)
                target = data[:, 3] == 1
                if target.sum() < 16 or not np.isfinite(data).all():
                    return self.send_error(400)
                rows = predict(estimator, session, data[:, :3].copy(), target)
                body = json.dumps(rows, allow_nan=False).encode()
            except Exception:
                traceback.print_exc()
                return self.send_error(500, "Contact-GraspNet inference failed")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

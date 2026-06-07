import json

from sleap.gui.learning import runners
from sleap.nn.config import TrainingJobConfig
from sleap.nn.monitor import LossViewer


def test_monitor_release(qtbot):
    win = LossViewer()
    win.show()
    assert win.progress_address.startswith("tcp://127.0.0.1:")
    assert win.progress_address != "tcp://127.0.0.1:9001"
    assert win.controller_address.startswith("tcp://127.0.0.1:")
    assert win.controller_address != "tcp://127.0.0.1:9000"
    win.close()

    # Make sure the first monitor released its zmq socket
    win2 = LossViewer()
    win2.show()

    # Make sure batches to show field is working correction

    # It should default to "All"
    assert win2.batches_to_show == -1
    assert win2.batches_to_show_field.currentText() == "All"

    # And it should update batches_to_show property
    win2.batches_to_show_field.setCurrentText("200")
    assert win2.batches_to_show == 200

    win2.close()


def test_monitor_without_controller(qtbot):
    win = LossViewer(show_controller=False)
    win.show()

    assert win.progress_address.startswith("tcp://127.0.0.1:")
    assert win.progress_address != "tcp://127.0.0.1:9001"
    assert win.controller_address is None

    win.close()


def test_train_subprocess_preserves_zmq_addresses(monkeypatch):
    job = TrainingJobConfig()
    job.outputs.run_name = "test_run"
    job.outputs.zmq.publish_address = "tcp://127.0.0.1:49152"
    job.outputs.zmq.controller_address = "tcp://127.0.0.1:49153"

    saved_config = {}
    original_save_json = TrainingJobConfig.save_json

    def capture_save_json(self, filename):
        saved_config.update(json.loads(self.to_json()))
        original_save_json(self, filename)

    monkeypatch.setattr(runners, "SKIP_TRAINING", True)
    monkeypatch.setattr(TrainingJobConfig, "save_json", capture_save_json)

    runners.train_subprocess(job_config=job, labels_filename="labels.slp")

    assert (
        saved_config["outputs"]["zmq"]["publish_address"]
        == "tcp://127.0.0.1:49152"
    )
    assert (
        saved_config["outputs"]["zmq"]["controller_address"]
        == "tcp://127.0.0.1:49153"
    )

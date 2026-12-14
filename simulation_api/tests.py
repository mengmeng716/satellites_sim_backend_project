from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase
from rest_framework.test import APIRequestFactory

from src.simulation.data_model import LinksQualitiesValue, NodeAttribute, SatelliteNodeState, TopologyState
from src.simulation.engine import ReadWriteLock, SimulationEngine
from .views import (
    CapacityLatestView,
    CorrelationLatestView,
    GLOBAL_ENGINES,
    LinkPredictionLinkView,
    LinkPredictionLatestView,
    TopologyReconstructionLatestView,
    _cache_prediction_chunk,
)


class CorrelationLatestTests(SimpleTestCase):
    def test_sample_report_contains_actual_chart_data(self):
        response = CorrelationLatestView.as_view()(APIRequestFactory().get("/"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["constellationId"], "3600")
        self.assertEqual(response.data["dataSource"], "synthetic")
        self.assertEqual(len(response.data["sankey"]["links"]), 14)
        self.assertEqual(response.data["lagged_causality"]["curve"]["corr"][-1], -0.2293)
        self.assertEqual(sum(response.data["reconfiguration"]["histogram"]["counts"]), 1024)

    def test_other_constellation_does_not_receive_3600_sample(self):
        with patch("simulation_api.views._build_reports", return_value=({}, {"constellationName": "other"})) as build:
            response = CorrelationLatestView.as_view()(APIRequestFactory().get("/", {"constellation_id": "432"}))
        build.assert_called_once_with("432")
        self.assertEqual(response.data, {"constellationName": "other"})

    def test_missing_sample_is_an_error_not_a_fallback(self):
        with patch("simulation_api.views.CORRELATION_SAMPLE_3600") as path:
            path.open.side_effect = FileNotFoundError("sample missing")
            response = CorrelationLatestView.as_view()(APIRequestFactory().get("/"))
        self.assertEqual(response.status_code, 500)


class CapacityLatestTests(SimpleTestCase):
    def test_capacity_snapshot_never_falls_back_to_another_constellation(self):
        factory = APIRequestFactory()
        view = CapacityLatestView.as_view()
        report432 = {"Capacity": {"CapacityGainPct": 30}}
        report3600 = {"Capacity": {"CapacityGainPct": 50}}
        with patch.dict(GLOBAL_ENGINES, {
            "sim_432": SimpleNamespace(latest_capacity_evaluation=report432),
            "sim_3600": SimpleNamespace(latest_capacity_evaluation=report3600),
        }, clear=True):
            self.assertEqual(view(factory.get("/", {"constellation_id": "432"})).data, report432)
            self.assertEqual(view(factory.get("/", {"constellation_id": "3600"})).data, report3600)
            self.assertEqual(view(factory.get("/", {"constellation_id": "other"})).status_code, 404)

        with patch.dict(GLOBAL_ENGINES, {
            "sim_432": SimpleNamespace(latest_capacity_evaluation=None),
            "sim_3600": SimpleNamespace(latest_capacity_evaluation=report3600),
        }, clear=True):
            self.assertEqual(view(factory.get("/", {"constellation_id": "432"})).status_code, 404)


class LinkPredictionSnapshotTests(SimpleTestCase):
    def setUp(self):
        self.engine = SimpleNamespace(_last_prediction_accuracy=None)
        self.factory = APIRequestFactory()

    def test_complete_prediction_is_available_without_accuracy(self):
        _cache_prediction_chunk(self.engine, {
            "chunk_index": 1, "total_chunks": 2, "ConstellationId": 3600,
            "Inference_time": 1.5, "LinksPredTopology": [
                {"Timestamp": 1, "NetworkAverageHeadroomScore": 82.5,
                 "NetworkHealth": {"Availability": 0.9, "CongestionResilience": 0.8,
                                   "MeanAchievableRateGbps": 80.0, "NominalRateGbps": 100.0,
                                   "MeanDelayJitterMs": 0.01, "MaxDelayJitterMs": 0.02,
                                   "JitterValidLinkCount": 59, "JitterTotalLinkCount": 60}}
            ],
        })
        self.assertFalse(hasattr(self.engine, "latest_prediction_dashboard"))
        _cache_prediction_chunk(self.engine, {
            "chunk_index": 2, "total_chunks": 2, "ConstellationId": 3600,
            "Inference_time": 1.5, "LinksPredTopology": [{"Timestamp": 2}],
        })
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": self.engine}, clear=True):
            response = LinkPredictionLatestView.as_view()(self.factory.get(
                "/api/simulation/link-prediction/latest", {"simulation_id": "sim_3600"}
            ))
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.data["accuracy"])
        self.assertEqual(
            response.data["prediction"]["LinksPredTopology"],
            [{"Timestamp": 1, "NetworkAverageHeadroomScore": 82.5,
              "NetworkHealth": {"Availability": 0.9, "CongestionResilience": 0.8,
                                "MeanAchievableRateGbps": 80.0, "NominalRateGbps": 100.0,
                                "MeanDelayJitterMs": 0.01, "MaxDelayJitterMs": 0.02,
                                "JitterValidLinkCount": 59, "JitterTotalLinkCount": 60}},
             {"Timestamp": 2}],
        )
        self.assertEqual(response.data["prediction"]["Inference_time"], 1.5)

    def test_incomplete_chunks_do_not_replace_previous_prediction(self):
        self.engine.latest_prediction_dashboard = {"LinksPredTopology": [{"Timestamp": 0}]}
        _cache_prediction_chunk(self.engine, {
            "chunk_index": 2, "total_chunks": 2, "LinksPredTopology": [{"Timestamp": 2}],
        })
        self.assertEqual(self.engine.latest_prediction_dashboard["LinksPredTopology"], [{"Timestamp": 0}])

    def test_unknown_simulation_is_not_replaced_by_another(self):
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": self.engine}, clear=True):
            response = LinkPredictionLatestView.as_view()(self.factory.get(
                "/api/simulation/link-prediction/latest", {"simulation_id": "sim_432"}
            ))
        self.assertEqual(response.status_code, 404)

    def test_accuracy_can_be_returned_without_prediction(self):
        self.engine._last_prediction_accuracy = {"Accuracy": 0.65}
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": self.engine}, clear=True):
            response = LinkPredictionLatestView.as_view()(self.factory.get(
                "/api/simulation/link-prediction/latest", {"simulation_id": "sim_3600"}
            ))
        self.assertIsNone(response.data["prediction"])
        self.assertEqual(response.data["accuracy"]["Accuracy"], 0.65)


class LinkPredictionLinkTests(SimpleTestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        self.view = LinkPredictionLinkView.as_view()
        self.engine = SimpleNamespace(latest_prediction_result={
            "LinksPredTopology": [
                {"Timestamp": "t0", "Topology": {
                    "1": [["2", {"Capacity": 12.0, "PredFlow": 3.0, "PredictionValid": True}]],
                }},
                {"Timestamp": "t1", "Topology": {
                    "2": [["1", {"Capacity": 11.0, "DelayJitter": 0.0, "DelayJitterValid": True}]],
                }},
                {"Timestamp": "t2", "Topology": {}},
            ],
        })

    def request(self, **params):
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": self.engine}, clear=True):
            return self.view(self.factory.get("/", {
                "simulation_id": "sim_3600", "src": "1", "dst": "2",
                "forecast_timestamp": "t0", **params,
            }))

    def test_all_steps_and_reverse_link_are_returned_without_hot_link_filter(self):
        response = self.request()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["forecast_timestamp"], "t0")
        self.assertEqual(response.data["steps"], [
            {"timestamp": "t0", "metrics": {"Capacity": 12.0, "PredFlow": 3.0, "PredictionValid": True}},
            {"timestamp": "t1", "metrics": {"Capacity": 11.0, "DelayJitter": 0.0, "DelayJitterValid": True}},
            {"timestamp": "t2", "metrics": None},
        ])

    def test_mismatched_forecast_and_invalid_ids_are_rejected(self):
        self.assertEqual(self.request(forecast_timestamp="old").status_code, 409)
        self.assertEqual(self.request(src="not-an-id").status_code, 400)
        self.assertEqual(self.request(simulation_id="sim_432").status_code, 404)


class TopologyReconstructionSnapshotTests(SimpleTestCase):
    def setUp(self):
        self.factory = APIRequestFactory()

    def test_reconstruction_event_excludes_full_topology(self):
        messages = []
        engine = SimpleNamespace(backend_callback=lambda kind, data: messages.append((kind, data)))
        result = {
            "ConstellationId": 3600,
            "Timestamp": 123,
            "TopologyUpdate": 1,
            "TopDifference": {"1": [["2"], []]},
            "TopQualities": {"AverageHopsAfter": 2.5},
            "newTopology": {"large": "x" * 1000000},
        }
        SimulationEngine.notify_backend(engine, "topology_reconstruction_result", result)
        self.assertEqual(len(messages), 1)
        kind, payload = messages[0]
        self.assertEqual(kind, "topology_reconstruction_result")
        self.assertNotIn("newTopology", payload)
        self.assertEqual(payload["TopologyUpdate"], 1)
        self.assertEqual(payload["TopDifference"], result["TopDifference"])
        self.assertEqual(payload["TopQualities"], result["TopQualities"])
        self.assertIn("newTopology", result)

    def test_latest_snapshot_is_scoped_to_the_requested_simulation(self):
        reconstruction = {"Timestamp": 123, "TopologyUpdate": 0, "TopDifference": {}}
        engine = SimpleNamespace(latest_topology_dashboard=reconstruction)
        view = TopologyReconstructionLatestView.as_view()
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": engine}, clear=True):
            response = view(self.factory.get(
                "/api/simulation/topology-reconstruction/latest", {"simulation_id": "sim_3600"}
            ))
            missing = view(self.factory.get(
                "/api/simulation/topology-reconstruction/latest", {"simulation_id": "sim_432"}
            ))
        self.assertEqual(response.data["reconstruction"], reconstruction)
        self.assertEqual(missing.status_code, 404)

    def test_running_simulation_without_reconstruction_returns_null(self):
        with patch.dict(GLOBAL_ENGINES, {"sim_3600": SimpleNamespace()}, clear=True):
            response = TopologyReconstructionLatestView.as_view()(self.factory.get(
                "/api/simulation/topology-reconstruction/latest", {"simulation_id": "sim_3600"}
            ))
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.data["reconstruction"])

    def test_macro_cycle_pushes_reconstruction_without_queuing_database_write(self):
        prediction = {"PredictionHorizon": 1}
        reconstruction = {"TopologyUpdate": 1, "TopQualities": {"AverageHopsAfter": 2}}
        original_topology, updated_topology = object(), object()
        capacity = {
            "Capacity": {"CapacityBefore": 1, "CapacityAfter": 2, "CapacityGainPct": 100},
            "Availability": {"Availability": 1},
            "Verdict": {"Passed": 1, "Total": 1},
        }
        engine = SimpleNamespace(
            _stop_event=SimpleNamespace(is_set=Mock(side_effect=[False, False, True])),
            _macro_event=SimpleNamespace(wait=Mock(), clear=Mock()),
            _macro_done=SimpleNamespace(set=Mock()),
            current_time=150,
            _prediction_buffer=[object()],
            link_predictor=SimpleNamespace(input_len=1),
            _finalize_active_prediction_accuracy=Mock(),
            _print_pending_prediction_accuracy=Mock(),
            _prediction_window_to_model_input=Mock(return_value=(SimpleNamespace(shape=(1, 1, 1)), [("1", "2")])),
            link_prediction_execution=Mock(return_value=prediction),
            link_state_records_update=Mock(return_value=[]),
            _refresh_ground_station_numbers=Mock(return_value=0),
            get_current_states=Mock(return_value=(original_topology, None)),
            topology_reconstruction_execution=Mock(return_value=updated_topology),
            _last_topology_reconstruction_result=reconstruction,
            update_topology_state=Mock(),
            capacity_evaluation_update=Mock(return_value=capacity),
            notify_backend=Mock(),
            _print_macro_snapshot=Mock(),
            _print_topology_reconstruction_result=Mock(),
            _start_prediction_accuracy_if_applicable=Mock(),
        )
        with patch("simulation_api.db_services.build_key_metrics_payload", return_value={}), \
                patch("simulation_api.db_services.save_reconstruction_results.delay") as save:
            SimulationEngine._macro_loop(engine)

        engine.update_topology_state.assert_called_once_with(updated_topology)
        engine.notify_backend.assert_any_call("topology_reconstruction_result", reconstruction)
        engine._start_prediction_accuracy_if_applicable.assert_called_once()
        engine._macro_done.set.assert_called_once()
        save.assert_not_called()


class RealtimeTopologyTests(SimpleTestCase):
    def test_topology_updates_are_pushed_without_queuing_database_writes(self):
        messages = []
        engine = SimpleNamespace(
            state_rw_lock=ReadWriteLock(),
            _current_utc=Mock(return_value=None),
            _sync_topology_load_metrics_locked=Mock(),
            _sync_timestamps_locked=Mock(),
            _last_notified_links={},
            current_time=0,
            notify_backend=lambda kind, data: messages.append((kind, data)),
        )
        link = LinksQualitiesValue(link_distance=500, current_flow=2.5)
        topology = TopologyState(
            constellation_id="3600",
            timestamp=123,
            new_topology={"1": {str(i): link for i in range(2, 503)}},
        )

        with patch("simulation_api.db_services.save_realtime_link_states.delay") as save:
            SimulationEngine.update_topology_state(engine, topology)
            self.assertEqual([len(data["links"]) for _, data in messages], [500, 1])
            self.assertTrue(all(kind == "topology_state_update" for kind, _ in messages))
            self.assertEqual(messages[0][1]["links"][0]["CurrentFlow"], 2.5)
            self.assertEqual(messages[0][1]["constellation_id"], "3600")
            self.assertEqual(messages[0][1]["timestamp"], 123)
            self.assertEqual([data["chunk_index"] for _, data in messages], [1, 2])
            self.assertTrue(all(data["total_chunks"] == 2 for _, data in messages))
            self.assertEqual(save.call_count, 0)

            messages.clear()
            SimulationEngine.update_topology_state(engine, topology)
            self.assertEqual(messages, [])
            engine.current_time = 15
            SimulationEngine.update_topology_state(engine, topology)
            self.assertEqual([len(data["links"]) for _, data in messages], [500, 1])
            self.assertEqual(save.call_count, 0)


class RealtimeNodeTests(SimpleTestCase):
    def test_node_updates_are_pushed_without_queuing_database_writes(self):
        messages = []
        engine = SimpleNamespace(
            state_rw_lock=ReadWriteLock(),
            node_state=None,
            _current_utc=Mock(return_value=None),
            _sync_node_load_metrics_locked=Mock(),
            _sync_timestamps_locked=Mock(),
            notify_backend=lambda kind, data: messages.append((kind, data)),
        )
        state = SatelliteNodeState(
            constellation_id="3600", timestamp=123,
            sat_list={"1": NodeAttribute(latitude=12.5, flow=2.5)},
        )

        with patch("simulation_api.db_services.save_realtime_node_states.delay") as save:
            SimulationEngine.update_node_state(engine, state)
            self.assertEqual(len(messages), 1)
            kind, payload = messages[0]
            self.assertEqual(kind, "node_state_update")
            self.assertEqual(payload["constellation_id"], "3600")
            self.assertEqual(payload["timestamp"], 123)
            self.assertEqual(payload["nodes"][0]["sat_id"], "1")
            self.assertEqual(payload["nodes"][0]["latitude"], 12.5)
            self.assertEqual(payload["nodes"][0]["flow"], 2.5)
            self.assertEqual(save.call_count, 0)

            next_state = SatelliteNodeState(
                constellation_id="3600",
                sat_list={"2": NodeAttribute(latitude=20)},
            )
            SimulationEngine.update_node_state(engine, next_state)
            self.assertEqual(list(engine.node_state.sat_list), ["2"])
            self.assertEqual(messages[-1][1]["nodes"][0]["sat_id"], "2")
            self.assertEqual(save.call_count, 0)

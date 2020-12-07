// Copyright 2020 Max Planck Institute for Software Systems

#ifndef SRC_CLOCKWORK_CONTROLLER_RL_H_
#define SRC_CLOCKWORK_CONTROLLER_RL_H_

#include <atomic>
#include <algorithm>
#include "clockwork/controller/scheduler.h"
#include "clockwork/controller/worker_tracker.h"
#include "clockwork/telemetry/controller_action_logger.h"
#include "clockwork/thread.h"
#include "clockwork/sliding_window.h"

#include "clockwork/controller/ppo_cpp/ppo2/ppo2.hpp"
#include "clockwork/controller/ppo_cpp/env/env.hpp"
#include "clockwork/controller/ppo_cpp/env/cloclwork_env.hpp"

namespace clockwork {

//RL
struct id_batch{
    unsigned worker_id;//assume each worker has one GPU
    unsigned batch_size;

     bool operator==(const id_batch &o) const {
        return worker_id == o.worker_id && batch_size == o.batch_size;
    }

    bool operator<(const id_batch &o) const {
        return worker_id < o.worker_id || (worker_id == o.worker_id && batch_size < o.batch_size);
    }

};

class RLScheduler : public Scheduler {
public:

    static const uint64_t print_interval = 10000000000UL; // 10 seconds
    static const uint64_t slo = 100000000UL; // 100ms
    static const uint64_t buffer = 10000000UL; // 10ms buffer
    static const uint64_t default_clock = 1380; // default gpu clock speed
    static const bool print_debug = false;
    static const int estimate_window_size = 10;
    static const float estimate_percentile;

    static const uint64_t schedule_ahead = 10000000UL; // schedule 10ms into the future

    class Request {
     public:
        uint64_t id;
        clientapi::InferenceRequest request;
        clientapi::InferenceResponse response;
        std::function<void(clientapi::InferenceResponse&)> callback;
        uint64_t deadline;
        uint64_t departure;


        Request(clientapi::InferenceRequest request,
            std::function<void(clientapi::InferenceResponse&)> callback);
        ~Request();

        void set_result(char* output, size_t output_size);
        void set_error(int status, std::string message);

        // Returns true if the result was successful and within the deadline
        void timeout(uint64_t now);
        bool complete(uint64_t now);
    };

    class Model;
    class Action {
     public:
        RLScheduler* scheduler;
        Model* model;
        ControllerActionTelemetry telemetry;
        std::shared_ptr<workerapi::Infer> action = std::make_shared<workerapi::Infer>();
        std::shared_ptr<workerapi::ErrorResult> error = nullptr;
        std::shared_ptr<workerapi::InferResult> result = nullptr;
        std::vector<Request*> requests;

        explicit Action(Model* model);
        ~Action();

        void batch();
        void unbatch();
        void set_expectations(uint64_t exec_start, uint64_t duration, int clock, uint64_t earliest, uint64_t latest);
        void set_error(std::shared_ptr<workerapi::ErrorResult> &error);
        void set_result(std::shared_ptr<workerapi::InferResult> &result);

        // Returns the fraction of successful requests
        float complete(uint64_t now);
    };

    class GPU;
    class Model {
     public:
        std::map<unsigned, uint64_t> estimates;
        std::map<unsigned, SlidingWindow*> estimators;//batch execution time function

        uint64_t request_id_seed = 0;
        unsigned id;
        size_t weights_size;//RL
        size_t input_size;//RL
        size_t output_size;//RL
        size_t weights_transfer_time;//RL

        std::queue<Request*> queue;// keeping all requests for a model_id
        std::map<unsigned, uint64_t> modelstate; //RL map<worker_id, state> 0:W,1:H,2:W2H,3:H2W
        std::map<struct id_batch, uint64_t > pendingqueues;//RL # of pending requests for each batch_size that are sent to the worker and we are still waiting for the results
        //e.g. std::map<<worker_id, batch_size>, uint64_t > pendingqueues
        Model(BatchedModelState &state);

        void enqueue(Request* request);
        void check_timeouts(GPU* gpu, uint64_t now);
        Action* try_dequeue(GPU* gpu, uint64_t free_at, unsigned num_requests, uint64_t earliest, uint64_t latest);
        void add_measurement(unsigned batch_size, uint64_t duration, unsigned gpu_clock);
        uint64_t estimate(unsigned batch_size, int clock);
    };

    class GPU {
     public:
        RLScheduler* scheduler;//RL add this to access models
        network::controller::WorkerConnection* worker;// to send action
        WorkerTracker tracker;

        unsigned gpu_id;
        unsigned worker_id;

        GPU();

        void send_action(Action* action);
        void check_pending(unsigned model_id, unsigned num_requests, uint64_t earliest, uint64_t latest);
        void handle_error(Action* action, std::shared_ptr<workerapi::ErrorResult> &error);
        void handle_success(Action* action, std::shared_ptr<workerapi::InferResult> &result);
        void handle_result(Action* action, std::shared_ptr<workerapi::Result> &result);
        unsigned load_model_weights();
    };

    // Clockwork State
    std::vector<GPU*> gpus;
    unsigned num_gpus = 0;//num_gpus = num_workers
    uint64_t num_pending_requests = 0;// number of requests that arrived to the controller and are yet to be scheduled to a worker
    uint64_t pending_rewards = 0;
    uint64_t total_rewards = 0;
    std::map<unsigned, Model*> models;
    std::set<unsigned> dirty_model_state;//TODO: where to add? // RL
    Mat backendstate;// RL

    // Threads
    std::string actions_filename;
    ControllerActionTelemetryLogger* printer;
    std::thread thread;

    // Messages
    tbb::concurrent_queue<std::shared_ptr<workerapi::Result>> result_queue;
    tbb::concurrent_queue<Request*> request_queue;

    
    struct OutstandingAction { GPU* gpu; Action* action; };
    std::unordered_map<uint64_t, OutstandingAction> outstanding_actions;


    RLScheduler(std::string actions_filename = "/local/clockwork_action_log.tsv");

    // Methods
    void validate_clockwork_state(ClockworkState &state);
    void initialize_models(ClockworkState &state);
    void initialize_gpus(std::vector<network::controller::WorkerConnection*> workers,
                    ClockworkState &state);


    // Called when model loading has completed
    virtual void start(std::vector<network::controller::WorkerConnection*> workers,
                        ClockworkState &state);
    void run();

    // The actual scheduler interface implementation, invoked by worker network thread
    virtual void resultFromWorker(std::shared_ptr<workerapi::Result> result);
    void handle_result(std::shared_ptr<workerapi::Result> result);

    // The actual scheduler interface implementation, invoked by client network thread
    virtual void clientInfer(clientapi::InferenceRequest &request, 
        std::function<void(clientapi::InferenceResponse&)> callback);
    void handle_request(Request* request);

    //RL 
    std::vector<Mat> step(Mat action);
    uint64_t get_rewards();
    void get_complete_state();
    Mat get_state();
};

}

#endif // SRC_CLOCKWORK_CONTROLLER_RL_SCHEDULER_H_

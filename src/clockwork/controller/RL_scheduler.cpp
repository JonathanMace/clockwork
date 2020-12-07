#include "clockwork/controller/RL_scheduler.h"

namespace clockwork {

uint64_t action_id_seed = 0;

RLScheduler::RLScheduler(std::string actions_filename) 
    : actions_filename(actions_filename) {
}

RLScheduler::Request::Request(clientapi::InferenceRequest request,
    std::function<void(clientapi::InferenceResponse&)> callback) : 
        request(request), 
        callback(callback) {
    // Set the response header fields now
    response.header.user_request_id = request.header.user_request_id;
    response.header.message = "";
    response.model_id = request.model_id;
    response.batch_size = request.batch_size;
    response.output = nullptr;
    response.output_size = 0;
    response.deadline = request.arrival + RLScheduler::slo;

    this->deadline = response.deadline - RLScheduler::buffer;
}

RLScheduler::Request::~Request() {
    delete static_cast<char*>(request.input);
}

void RLScheduler::Request::set_result(char* output, size_t output_size) {
    response.header.status = clockworkSuccess;
    response.output = output;
    response.output_size = output_size;
}

void RLScheduler::Request::set_error(int status, std::string message) {
    response.header.status = status;
    response.header.message = message;
}

bool RLScheduler::Request::complete(uint64_t now) {
    if (print_debug) std::cout << ("Client <--  " + response.str() + "\n");

    // Set the departure time (controller.cpp can also do this, 
    // but we want to report departure time back to the action to determine goodput)
    this->departure = now;
    response.departure = now;

    callback(response);

    return response.header.status == clockworkSuccess && departure <= response.deadline;
}

void RLScheduler::Request::timeout(uint64_t now) {
    if (print_debug) std::cout << ("Client <--  " + response.str() + "\n");

    response.header.status = clockworkTimeout;
    response.departure = now;

    callback(response);
}

std::vector<unsigned> batch_lookup = {0,1,2,2,4,4,4,4,8,8,8,8,8,8,8,8,16};

RLScheduler::Model::Model(BatchedModelState &state, RLScheduler* Scheduler) : id(state.id) {//WEI

    //RL
    scheduler = Scheduler;
    weights_size = state.weights_size;
    input_size = state.input_size;
    output_size = state.output_size;
    weights_transfer_time = state.weights_transfer_time;

    // Store initial exec estimates
    for (auto &batch_size : state.supported_batch_sizes) {
        auto it = state.exec_duration.find(batch_size);
        if (it == state.exec_duration.end()) {
            estimates[batch_size] = 1000000UL; // Start with 0.1ms estimate
        } else {
            estimates[batch_size] = it->second * RLScheduler::default_clock;
        }
        estimators[batch_size] = new SlidingWindow(RLScheduler::estimate_window_size);
    }
}

void RLScheduler::Model::enqueue(Request* request) {
    request->id = request_id_seed++;
    queue.push(request);
}

//WEI
void RLScheduler::Model::check_timeouts(GPU* gpu, uint64_t now) {
    while (!queue.empty()) {
        Request* request = queue.front();
        if (request->deadline >= now + estimate(1, gpu->tracker.clock())) break;
        scheduler->pending_rewards -= 1;
        queue.pop();
        request->timeout(now);
        delete request;
    }
}

//WEI
RLScheduler::Action* RLScheduler::Model::try_dequeue(GPU* gpu, uint64_t free_at, unsigned num_requests, uint64_t earliest, uint64_t latest) {//RL try batching the requests as instructed, 
    //batching the max possible number of requests if the instruction is impossible 
    if (queue.empty()) return nullptr;

    check_timeouts(gpu, free_at);//? do we need a thread checking for timeouts
    //? do we need a thread enque requests

    unsigned max_batch_size = batch_lookup[std::min(16,std::min(num_requests, queue.size()))];
    if (max_batch_size == 0) return nullptr;

    uint64_t batch_deadline = queue.front()->deadline;

    int clock = gpu->tracker.clock();
    unsigned batch_size = 1;
    Action* action = new Action(this);
    while (true) {
        while (action->requests.size() < batch_size) {
            action->requests.push_back(queue.front());
            queue.pop();
        }

        if (batch_size * 2 > max_batch_size) break;

        uint64_t exec = estimate(batch_size * 2, clock);
        if (free_at + exec > batch_deadline) break;

        batch_size *= 2;
    }
    action->set_expectations(free_at, estimate(batch_size, clock), clock, earliest, latest);//RL
    action->batch();

    return action;
}


const float RLScheduler::estimate_percentile = 0.99;

void RLScheduler::Model::add_measurement(unsigned batch_size, uint64_t duration, unsigned gpu_clock) {
    auto it = estimators.find(batch_size);
    CHECK(it != estimators.end()) << "Unsupported batch size " << batch_size;
    auto estimator = it->second;
    estimator->insert(duration * gpu_clock);

    estimates[batch_size] = estimator->get_percentile(RLScheduler::estimate_percentile);
}

uint64_t RLScheduler::Model::estimate(unsigned batch_size, int clock) {
    unsigned effective_batch_size = batch_lookup[batch_size];
    return estimates[effective_batch_size] / clock;
}

RLScheduler::Action::Action(Model* model) : model(model) {
    action->id = action_id_seed++;
    action->model_id = model->id;
    action->earliest = util::now();
}

RLScheduler::Action::~Action() {
    if (result != nullptr) {
        delete result->output;
        delete action->input;
    }
}

void RLScheduler::Action::batch() {
    action->batch_size = requests.size();
    action->input_size = 0;
    for (Request* r : requests) {
        action->input_size += r->request.input_size;
    }
    action->input = new char[action->input_size];
    size_t offset = 0;
    for (Request* r : requests) {
        std::memcpy(action->input + offset, r->request.input, r->request.input_size);
        offset += r->request.input_size;
    }
}

void RLScheduler::Action::unbatch() {
    size_t single_output_size = result->output_size / requests.size();
    size_t offset = 0;
    for (unsigned i = 0; i < requests.size(); i++) {
        char* output = new char[single_output_size];
        std::memcpy(output, result->output + offset, single_output_size);
        offset += single_output_size;

        requests[i]->set_result(output, single_output_size);
    }
}

void RLScheduler::Action::set_error(std::shared_ptr<workerapi::ErrorResult> &error) {
    this->error = error;
    for (Request* request : requests) {
        request->set_error(clockworkError, error->message);
    }
}

void RLScheduler::Action::set_result(std::shared_ptr<workerapi::InferResult> &result) {
    this->result = result;
    this->unbatch();
}

float RLScheduler::Action::complete(uint64_t now) {
    float successful_requests = 0;
    float total_requests = 0;
    for (Request* request : requests) {
        if (request->complete(now)) {
            successful_requests += 1;
        }
        total_requests += 1;
        delete request;
    }
    return successful_requests / total_requests;
}

//WEI
void RLScheduler::Action::set_expectations(uint64_t exec_start, uint64_t duration, int clock, uint64_t earliest, uint64_t latest) {
    action->expected_duration = duration;
    action->expected_exec_complete = exec_start + duration;
    action->expected_gpu_clock = clock;
    action->earliest = earliest;
    action->latest = std::min(latest,std::max(action->expected_exec_complete, action->earliest+RLScheduler::schedule_ahead)) ;//? latest only
}

RLScheduler::GPU::GPU() : tracker(RLScheduler::default_clock) {
}

void RLScheduler::GPU::send_action(Action* action) {
    auto &infer = action->action;
    infer->gpu_id = gpu_id;
    infer->worker_id = worker_id;

    action->telemetry.set(infer);

    // Update GPU state
    tracker.add(infer->id, infer->expected_duration);

    // Save it and send
    scheduler->outstanding_actions[infer->id] = {this, action};
    worker->sendAction(infer);

    if (print_debug) std::cout << ("Worker <--  " + infer->str() + "\n");
}

//WEI
void RLScheduler::GPU::handle_error(Action* action, std::shared_ptr<workerapi::ErrorResult> &error) {
    std::cout << ("Worker  --> " + error->str() + "\n");

    action->telemetry.set(error);
    
    // Update GPU state tracking
    tracker.error(error->id, util::now());

    action->set_error(error);
    CHECK(action->complete(util::now()) == 0) << "ErrorResult should not result in successful requests";

    scheduler->printer->log(action->telemetry);

    unsigned batch_size = action->requests.size();//RL
    scheduler->models[model->id]->pendingqueues[id_batch{worker_id, batch_size }] -= batch_size;//RL

    delete action;
}

//WEI
void RLScheduler::GPU::handle_success(Action* action, std::shared_ptr<workerapi::InferResult> &result) {
    action->telemetry.set(result);

    // Update GPU state tracking
    tracker.success(result->id, result->exec.end);
    tracker.update_clock(result->gpu_clock);

    // Update model execution tracking
    action->model->add_measurement(action->action->batch_size, result->exec.duration, result->gpu_clock);

    action->set_result(result);
    action->telemetry.goodput = action->complete(util::now());

    scheduler->printer->log(action->telemetry);

    unsigned batch_size = action->requests.size();//RL
    scheduler->models[model->id]->pendingqueues[id_batch{worker_id, batch_size }] -= batch_size;//RL

    delete action;
}

//WEI
void RLScheduler::GPU::handle_result(Action* action, std::shared_ptr<workerapi::Result> &result) {
    if (auto error = std::dynamic_pointer_cast<workerapi::ErrorResult>(result)) {
        this->scheduler->pending_rewards -= 1;//RL
        handle_error(action, error);//RL

    } else if (auto infer = std::dynamic_pointer_cast<workerapi::InferResult>(result)) {
        if (action->requests[0]->deadline < util::now() ){// check deadline
            this->scheduler->pending_rewards -= 1;//RL
            std::shared_ptr<workerapi::ErrorResult> error;
            error->id = result->id;
            error->action_type = result->action_type;
            error->status = clockworkTimeout;
            error->action_received = result->action_received;
            error->result_sent = result->result_sent;
            error->result_received = result->result_received;
            error->clock_delta = result->clock_delta;
            error->message = "Timeout";
            handle_error(action, error);//RL 
        }else{
        this->scheduler->pending_rewards += 1;//RL
        handle_success(action, infer);//RL
        }

    } else {
        CHECK(false) << "Unexpected response to Infer action" << result->str();

    }
}

//WEI
unsigned RLScheduler::GPU::load_model_weights() {
    unsigned action_count = 0;
    for (auto &p : scheduler->models) {
        auto load = std::make_shared<workerapi::LoadWeights>();
        load->id = action_id_seed++;
        load->gpu_id = gpu_id;
        load->model_id = p.first;
        load->earliest = 0;
        load->latest = UINT64_MAX;

        p.second->modelstate[worker_id] = 2;//RL TODO: will new model be added? 2:W2H
        worker->sendAction(load);
        action_count++;
    }
    return action_count;
}

//WEI step_infer
void RLScheduler::GPU::check_pending(unsigned model_id, unsigned num_requests, uint64_t earliest, uint64_t latest) {//RL
    uint64_t schedule_until = util::now() + schedule_ahead;
    uint64_t available;
    if ((available = tracker.available()) < schedule_until &&  scheduler->models[model_id]->modelstate[worker_id] == 1) {

        unsigned requests_processed = 0;
        while(requests_processed < num_requests && !scheduler->models[model_id]->queue.empty()){

            Action* action = scheduler->models[model_id]->try_dequeue(this, available, num_requests - requests_processed, earliest,  latest);//RL

            if (action != nullptr) {
                unsigned batch_size = action->requests.size();
                scheduler->num_pending_requests -= batch_size;
                scheduler->models[model_id]->pendingqueues[id_batch{worker_id,  batch_size}] += batch_size;
                send_action(action);
                requests_processed += batch_size;
                scheduler->dirty_model_state.add(model.id);
            }

        }
    }
    //TODO what to do when model is not loaded?
    //cancel and negative reward 
    //pending requests -- 
}

void RLScheduler::validate_clockwork_state(ClockworkState &state) {
    unsigned cache_size = state.workers[0].gpus[0].weights_cache_total_pages;
    for (auto &worker : state.workers) {
        for (auto &gpu : worker.gpus) {
            CHECK(gpu.weights_cache_total_pages == cache_size) 
                << "Expect same cache size on all GPUs";
        }
    }

    for (auto &p : state.workers[0].models) {
        unsigned model_id = p.first;
        for (auto &worker : state.workers) {
            CHECK(worker.models.find(model_id) != worker.models.end()) 
                << "Inconsistent models across workers";
        }
    }
}

void RLScheduler::initialize_models(ClockworkState &state) {
    unsigned max_pages = state.workers[0].gpus[0].weights_cache_total_pages;

    unsigned total = 0;
    std::vector<unsigned> models_to_load;
    for (auto &p : state.workers[0].models) {
        auto &model = p.second;
        if (total + model.num_weights_pages < max_pages) {
            total += model.num_weights_pages;

            this->models[model.id] = new Model(model, this);//RL whatsnew: model static status
        }
    }

    std::cout << "Created " << this->models.size() << " models using " 
              << total << "/" << max_pages << " pages (" 
              << (total*100)/max_pages << "%)" << std::endl;
}

//WEI
void RLScheduler::initialize_gpus(std::vector<network::controller::WorkerConnection*> workers,
                ClockworkState &state) 
{
    for (WorkerState &worker : state.workers) {
        for (GPUState &gpustate : worker.gpus) {
            GPU* gpu = new GPU();
            gpu->scheduler = this;
            gpu->worker = workers[worker.id];
            gpu->worker_id = worker.id;
            gpu->gpu_id = gpustate.id;
            gpus.push_back(gpu);

            //RL
            for (auto model : this->models){  
                model.modelstate[gpu->worker_id] = 0;//0:W set all models in a gpu to warm since they are not to be loaded
            }
            num_gpus++;

            std::cout << "Create Worker-" << gpu->worker_id << " GPU-" << gpu->gpu_id << std::endl;
        }
    }

    std::cout << "Created " << gpus.size() << " Worker-GPUs" << std::endl;
}


// Called when model loading has completed //WEI
void RLScheduler::start(std::vector<network::controller::WorkerConnection*> workers,
                    ClockworkState &state) 
{
    validate_clockwork_state(state);
    initialize_models(state);//RL
    initialize_gpus(workers, state);//RL
    get_complete_state();//RL

    this->thread = std::thread(&RLScheduler::run, this);
    threading::initHighPriorityThread(this->thread);
}

//WEI
void RLScheduler::handle_request(Request* request) {
    // Enqueue the request to the model
    auto it = models.find(request->request.model_id);
    if (it == models.end()) {
        request->set_error(clockworkError, "Invalid model ID");
        CHECK(!request->complete(util::now())) << "Erroneous request should not be successful";
        delete request;
        return;
    }

    Model* model = it->second;
    model->enqueue(request);

    num_pending_requests++;//RL
}

//RL
void RLScheduler::handle_result(std::shared_ptr<workerapi::Result> result) {
    auto it = outstanding_actions.find(result->id);
    CHECK(it != outstanding_actions.end()) 
        << "Received result for non-existent action " << result->str();

    OutstandingAction o = it->second;
    outstanding_actions.erase(it);

    o.gpu->handle_result(o.action, result);//RL
}

//WEI //RL
std::vector<Mat> RLScheduler::step(Mat action) {
    for(unsigned i = 0; i < this->num_gpus; i++){
        unsigned idx = i * 6;
        unsigned action_type = action(0,idx);
        unsigned worker_id = action(0,idx+1);//one worker has one gpu by default  
        unsigned model_id = action(0,idx+2);
        unsigned num_requests = action(0,idx+3) + 1;
        uint64_t earliest = action(0,idx+4);
        uint64_t latest = action(0,idx+5);

        if(action_type == 1){// NULL = 0,INFER = 1,CANCEL = 2,LOAD_WEIGHTS = 3,EVICT_WEIGHTS = 4
            gpus[worker_id]->check_pending(model_id, num_requests, earliest, latest);//RL
        }


    }
    return {get_state(), get_rewards(), false, {}};//TODO
}

//WEI
void RLScheduler::run() {
    // Load weights for all models
    unsigned outstanding_loads = 0;
    for (GPU* gpu : gpus) {
        outstanding_loads += gpu->load_model_weights();//RL
    }

    // Wait for the weights to load
    while (outstanding_loads > 0) {
        std::shared_ptr<workerapi::Result> result;
        while (!result_queue.try_pop(result)) ;

        if (auto load = std::dynamic_pointer_cast<workerapi::LoadWeightsResult>(result)) {
            outstanding_loads--;
        } else {
            CHECK(false) << "RLScheduler error during model load phase: " 
                         << result->str();
        }
    }
    //RL set model_state hot
    for (auto &model : models){
        for(int i = 0; i < num_gpus; i ++){
            model.modelstate[i] = 1;
        }
        dirty_model_state.add(model.id);
    }

    // Create and start the printer thread
    printer = ControllerActionTelemetry::log_and_summarize(actions_filename, print_interval);

    //TODO:
    //init gym RL env here:
    bool training = false;
    std::unique_ptr<Env> wrapped_env = std::make_unique<ClockworkEnv>(this);
    EnvNormalize env{std::move(wrapped_env),training};
    const std::string final_graph_path{"./exp/ppo_cpp/resources/ppo2_graph.meta.txt"};
    PPO2 algorithm {final_graph_path,env,
                    .99,num_batch_steps.Get(),entropy.Get(),learning_rate.Get(),.5,.5,.95,32,num_epochs.Get(),clip_range.Get(),-1,tb_path
    };


    while(true){
      Request* request;
      while (request_queue.try_pop(request)) {
          handle_request(request);//RL  wrap requests into model specific queue and scheduler queue
      }
      
      std::shared_ptr<workerapi::Result> result;
      while (result_queue.try_pop(result)) {
          handle_result(result);//RL
      }  
      
      Mat action = algorithm.eval(get_state()); 
      std::vector<Mat> outputs  = env.step(action); // lock?
      Mat obs = std::move(outputs[0]);
      total_rewards += outputs[1];
      
    }
}

// The actual scheduler interface implementation, invoked by worker network thread
void RLScheduler::resultFromWorker(std::shared_ptr<workerapi::Result> result)
{
    if (print_debug) std::cout << ("Worker  --> " + result->str() + "\n");

    result_queue.push(result);
}

// The actual scheduler interface implementation, invoked by client network thread
void RLScheduler::clientInfer(clientapi::InferenceRequest &request, 
    std::function<void(clientapi::InferenceResponse&)> callback)
{
    if (print_debug) std::cout << ("Client  --> " + request.str() + "\n");

    request_queue.push(new Request(request, callback));
}

uint64_t RLScheduler::get_rewards(){
    uint64_t rewards = pending_rewards;
    pending_rewards = 0;
    return rewards;
}

void RLScheduler::get_complete_state(){//WEI
    int elements_per_model = 9 + 4 * num_gpus + 5 * num_gpus;
    int num_models = models.size();
    backendstate = Mat::Zero(1,elements_per_model * num_models);// zero intinialization
    for(int i = 0; i < num_models; i ++){
        //model weight in MB, input size in KB, output size in KB
        int idx = elements_per_model * i
        Model* model = models[i];
        backendstate(0,idx) = model->weights_size;
        backendstate(0,idx+1) = model->input_size;
        backendstate(0,idx+2) = model->output_size;
        //tranfer and execution times in ms
        backendstate(0,idx+3) = model->weights_transfer_time;
        backendstate(0,idx+4) = model->estimate(1, model->gpu->tracker.clock());
        backendstate(0,idx+5) = model->estimate(2, model->gpu->tracker.clock());
        backendstate(0,idx+6) = model->estimate(4, model->gpu->tracker.clock());
        backendstate(0,idx+7) = model->estimate(8, model->gpu->tracker.clock());
        backendstate(0,idx+8) = model->estimate(16, model->gpu->tracker.clock());

        //4 model states (hot, cold, hot2cold, cold2hot)
        for(int j = 0; j < num_gpus; j ++){
            uint64_t modelstate = model->modelstate[j];
            backendstate(0,idx+9+j) = modelstate == 0 ? 1:0;
            backendstate(0,idx+9+j+1) = modelstate == 1 ? 1:0;
            backendstate(0,idx+9+j+2) = modelstate == 2 ? 1:0;
            backendstate(0,idx+9+j+3) = modelstate == 3 ? 1:0;
        }

        //requests profile for each batch size, all zero for initial stage

    }
}

Mat RLScheduler::get_state(){
    int elements_per_model = 9 + 4 * num_gpus + 5 * num_gpus;
    for(auto model_id : dirty_model_state){
        //model weight in MB, input size in KB, output size in KB
        int idx = elements_per_model * model_id
        Model* model = models[model_id];

        //tranfer and execution times in ms
        backendstate(0,idx+4) = model->estimate(1, model->gpu->tracker.clock());
        backendstate(0,idx+5) = model->estimate(2, model->gpu->tracker.clock());
        backendstate(0,idx+6) = model->estimate(4, model->gpu->tracker.clock());
        backendstate(0,idx+7) = model->estimate(8, model->gpu->tracker.clock());
        backendstate(0,idx+8) = model->estimate(16, model->gpu->tracker.clock());

        //4 model states (hot, cold, hot2cold, cold2hot)
        for(int j = 0; j < num_gpus; j ++){
            uint64_t modelstate = model->modelstate[j];
            backendstate(0,idx+9+j) = modelstate == 0 ? 1:0;
            backendstate(0,idx+9+j+1) = modelstate == 1 ? 1:0;
            backendstate(0,idx+9+j+2) = modelstate == 2 ? 1:0;
            backendstate(0,idx+9+j+3) = modelstate == 3 ? 1:0;
        }

        for(int k = 0; k < num_gpus; k ++){
            // requests profile for each batch size
            current_idx = (idx + 9) + (j + 4) + (5 * k)

            backendstate(0,current_idx) = model->pendingqueues(id_batch{num_gpus,1});
            backendstate(0,current_idx + 1) = model->pendingqueues(id_batch{num_gpus,2});
            backendstate(0,current_idx + 2) = model->pendingqueues(id_batch{num_gpus,4});
            backendstate(0,current_idx + 3) = model->pendingqueues(id_batch{num_gpus,8});
            backendstate(0,current_idx + 4) = model->pendingqueues(id_batch{num_gpus,16});

        }

    }

    dirty_model_state = std::set();
    return backendstate;
}

}

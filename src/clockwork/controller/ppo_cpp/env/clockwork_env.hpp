#ifndef PPO_CPP_CLOCKWORK_ENV_HPP
#define PPO_CPP_CLOCKWORK_ENV_HPP


#include <algorithm>
#include <unordered_map> 
#include "env.hpp"
#include "../common/matrix_clamp.hpp"
#include "../../RL_scheduler.h"

using namespace std;

class ClockworkEnv : public Env
{
public:
    explicit ClockworkEnv(RLScheduler scheduler, int action_size):action_space_size(action_size)
    {
        myScheduler = scheduler;
    }

    std::string get_action_space() override {
        return Env::SPACE_DISCRETE;
    }

    std::string get_observation_space() override {
        return Env::SPACE_CONTINOUS;
    }

    int get_action_space_size() override{
        return action_space_size;
    }

    int get_observation_space_size() override{
        return observation_space_size;
    }

    Mat reset() override {

    }

    std::vector<Mat> step(const Mat &actions) override {

        myScheduler->process();
        old_rew  = rewards;// TODO
        old_obs = obs;//TODO

        return {obs,rewards,dones};
    }

    void render() override {
    }

    float get_time() override {
    }

    Mat get_original_obs() override {
        return old_obs;
    }

    Mat get_original_rew() override {
        return old_rew;
    }

    void serialize(nlohmann::json& json) override {
    }

    void deserialize(nlohmann::json& json) override {
    }

protected:
    virtual Mat get_obs() {//TODO
        Mat obs {Mat(1,1)};
        obs(0,0) = fmod(get_time(),1);
        return std::move(obs);
    }

private:

    // action space [type, target_gpu, target_model, num_requests, relative_earliest_ms, relative_latest_ms]
    // type {Null,Cancel,LoadWeights,EvictWeights,Infer}
    static const int action_space_size; // to decide is action legal
    static const int observation_space_size = 1;// not sure where to use

    float reward_accumulator;

protected:
    Mat old_obs;
    Mat old_rew;
    RLScheduler myScheduler;
};

#endif

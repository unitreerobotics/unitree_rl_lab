//######FOR 3D Digital Twin


#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_RLBase.h"
#include "FSM/State_Crouch.h"

// -----------------------------------------------------------------------------
// Static FSM state objects
// -----------------------------------------------------------------------------

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

// Returns false if the FSM must NOT be started (e.g. another lowcmd publisher).
bool init_fsm_state();

namespace
{
    // =========================================================================
    // FSM STATE IDS
    // =========================================================================

    constexpr int kPassiveStateId  = 1;
    constexpr int kFixStandStateId = 2;
    constexpr int kVelocityStateId = 3;
    constexpr int kCrouchStateId   = 4;

    // =========================================================================
    // GLOBAL STATE
    // =========================================================================

    std::atomic<bool> g_dds_connected{false};
    std::atomic<bool> g_fsm_running{false};
    std::atomic<bool> g_exit_in_progress{false};
    std::atomic<bool> g_abort_sequence{false};

    std::mutex g_fsm_mutex;
    std::unique_ptr<CtrlFSM> g_fsm;

    std::string g_network_iface;

    // =========================================================================
    // MOTION SWITCHER (releases / restores the built-in motion control service)
    // =========================================================================

    std::unique_ptr<unitree::robot::b2::MotionSwitcherClient> g_msc;

    // Mode that was active before we released it (normally "mcf" on FW > 1.1.6).
    std::string g_prev_mode;

    std::atomic<bool> g_mode_released{false};

    // =========================================================================
    // OUTPUT
    //
    // websocketd communicates with this process using stdin/stdout.
    // Every JSON message must be a complete line.
    // =========================================================================

    std::mutex g_out_mutex;

    void send(const std::string& msg)
    {
        std::lock_guard<std::mutex> lock(g_out_mutex);

        std::cout << msg << std::endl;
        std::cout.flush();
    }

    // =========================================================================
    // SPORT SERVICE RELEASE / RESTORE
    // =========================================================================

    bool release_sport_mode()
    {
        if (!g_msc)
        {
            g_msc = std::make_unique<unitree::robot::b2::MotionSwitcherClient>();
            g_msc->SetTimeout(5.0f);
            g_msc->Init();
        }

        std::string form, name;

        if (g_msc->CheckMode(form, name) != 0)
        {
            send(R"({"status":"error","detail":"motion_switcher_check_failed"})");
            return false;
        }

        // Nothing active -> nothing to release (and nothing to restore later).
        if (name.empty())
        {
            send(R"({"status":"info","detail":"no_motion_mode_active"})");
            return true;
        }

        g_prev_mode = name;

        // Release until no mode is reported (can take a few tries).
        for (int i = 0; i < 10 && !name.empty(); ++i)
        {
            g_msc->ReleaseMode();
            std::this_thread::sleep_for(std::chrono::seconds(1));
            g_msc->CheckMode(form, name);
        }

        if (!name.empty())
        {
            send(R"({"status":"error","detail":"motion_switcher_release_failed"})");
            return false;
        }

        g_mode_released.store(true);
        send(R"({"status":"sport_mode_released"})");
        return true;
    }

    bool restore_sport_mode()
    {
        if (!g_mode_released.load() || !g_msc)
        {
            return true;
        }

        const std::string mode = g_prev_mode.empty() ? "mcf" : g_prev_mode;

        for (int i = 0; i < 3; ++i)
        {
            if (g_msc->SelectMode(mode) == 0)
            {
                g_mode_released.store(false);
                send(std::string(R"({"status":"sport_mode_restored","detail":")")
                     + mode + R"(","color":"green"})");
                return true;
            }

            std::this_thread::sleep_for(std::chrono::seconds(1));
        }

        send(R"({"status":"error","detail":"motion_switcher_restore_failed"})");
        return false;
    }

    // =========================================================================
    // DIGITAL TWIN STATE STREAM
    // =========================================================================

    std::atomic<bool> g_stream_run{false};

    std::thread g_stream_thread;

    // Unitree LowState subscriber.
    std::shared_ptr<unitree::robot::go2::subscription::LowState>
        g_lowstate_sub;

    // Protects the latest received state.
    std::mutex g_twin_state_mutex;

    std::shared_ptr<LowState_t> g_twin_state;


    // -------------------------------------------------------------------------

    void send_twin_state(
        const float* q,
        const float* dq,
        const float* tau,
        const float* quat)
    {
        char buffer[4096];

        int offset = 0;

        offset += std::snprintf(
            buffer + offset,
            sizeof(buffer) - offset,
            R"({"status":"robot_state","q":[)"
        );

        // q
        for (int i = 0; i < 12; ++i)
        {
            offset += std::snprintf(
                buffer + offset,
                sizeof(buffer) - offset,
                "%.6f%s",
                q[i],
                (i == 11 ? "" : ","));
        }

        offset += std::snprintf(
            buffer + offset,
            sizeof(buffer) - offset,
            R"(],"dq":[)"
        );

        // dq
        for (int i = 0; i < 12; ++i)
        {
            offset += std::snprintf(
                buffer + offset,
                sizeof(buffer) - offset,
                "%.6f%s",
                dq[i],
                (i == 11 ? "" : ","));
        }

        offset += std::snprintf(
            buffer + offset,
            sizeof(buffer) - offset,
            R"(],"tau":[)"
        );

        // torque
        for (int i = 0; i < 12; ++i)
        {
            offset += std::snprintf(
                buffer + offset,
                sizeof(buffer) - offset,
                "%.6f%s",
                tau[i],
                (i == 11 ? "" : ","));
        }

        offset += std::snprintf(
            buffer + offset,
            sizeof(buffer) - offset,
            R"(],"quat":[)"
        );

        // quaternion
        for (int i = 0; i < 4; ++i)
        {
            offset += std::snprintf(
                buffer + offset,
                sizeof(buffer) - offset,
                "%.6f%s",
                quat[i],
                (i == 3 ? "" : ","));
        }

        std::snprintf(
            buffer + offset,
            sizeof(buffer) - offset,
            R"(]})"
        );

        send(buffer);
    }



    void stream_state_loop()
    {
        send(R"({"status":"twin_stream_starting"})");

        if (!g_lowstate_sub)
        {
            send(
                R"({"status":"error","detail":"lowstate_subscriber_not_initialized"})"
            );

            return;
        }

        auto latest_state = std::make_shared<LowState_t>();

        g_twin_state = latest_state;

        // ---------------------------------------------------------------------
        // Give the DDS subscriber a little time to receive the first packet.
        // ---------------------------------------------------------------------

        bool received_first_state = false;

        auto start_time = std::chrono::steady_clock::now();

        while (g_stream_run.load())
        {
            // -----------------------------------------------------------------
            // Copy latest lowstate into our local state.
            //
            // LowState_t::wait_for_connection() / DDS implementation used by
            // this project maintains msg_ internally.
            // -----------------------------------------------------------------

            try
            {
                for (int i = 0; i < 12; ++i)
                {
                    latest_state->msg_.motor_state()[i] =
                        g_lowstate_sub->msg_.motor_state()[i];
                }

                for (int i = 0; i < 4; ++i)
                {
                    latest_state->msg_.imu_state().quaternion()[i] =
                        g_lowstate_sub->msg_.imu_state().quaternion()[i];
                }

                for (int i = 0; i < 12; ++i)
                {
                    latest_state->msg_.motor_state()[i].q() =
                        g_lowstate_sub->msg_.motor_state()[i].q();

                    latest_state->msg_.motor_state()[i].dq() =
                        g_lowstate_sub->msg_.motor_state()[i].dq();

                    latest_state->msg_.motor_state()[i].tau_est() =
                        g_lowstate_sub->msg_.motor_state()[i].tau_est();
                }
            }
            catch (...)
            {
                // Do not kill the websocket process if a malformed DDS packet
                // or SDK exception occurs.
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(20));

                continue;
            }

            // -----------------------------------------------------------------
            // Extract joint state
            // -----------------------------------------------------------------

            float q[12];
            float dq[12];
            float tau[12];
            float quat[4];

            for (int i = 0; i < 12; ++i)
            {
                q[i] =
                    latest_state->msg_.motor_state()[i].q();

                dq[i] =
                    latest_state->msg_.motor_state()[i].dq();

                tau[i] =
                    latest_state->msg_.motor_state()[i].tau_est();
            }

            for (int i = 0; i < 4; ++i)
            {
                quat[i] =
                    latest_state->msg_.imu_state().quaternion()[i];
            }



            const float quat_norm =
                std::sqrt(
                    quat[0] * quat[0] +
                    quat[1] * quat[1] +
                    quat[2] * quat[2] +
                    quat[3] * quat[3]);

            bool valid_state =
                std::isfinite(quat_norm) &&
                quat_norm > 0.1f;

            for (int i = 0; i < 12 && valid_state; ++i)
            {
                valid_state =
                    std::isfinite(q[i]) &&
                    std::isfinite(dq[i]);
            }

            // -----------------------------------------------------------------
            // First valid state
            // -----------------------------------------------------------------

            if (valid_state && !received_first_state)
            {
                received_first_state = true;

                send(
                    R"({"status":"robot_state_ready"})"
                );
            }


            if (valid_state)
            {
                send_twin_state(
                    q,
                    dq,
                    tau,
                    quat);
            }

            // -----------------------------------------------------------------
            // Detect timeout
            // -----------------------------------------------------------------

            const auto elapsed =
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - start_time);

            if (!received_first_state && elapsed.count() >= 5)
            {
                send(
                    R"({"status":"warning","detail":"waiting_for_lowstate"})"
                );

                // Reset timer so warning is not printed continuously.
                start_time =
                    std::chrono::steady_clock::now();
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(50));
        }

        send(
            R"({"status":"twin_stream_stopped"})"
        );
    }

    // =========================================================================
    // FSM YAML TRANSITION TIME
    // =========================================================================

    double transition_duration_seconds(
        const std::string& state_name,
        double fallback_seconds)
    {
        try
        {
            auto ts_node =
                param::config["FSM"][state_name]["ts"];

            if (ts_node &&
                ts_node.IsSequence() &&
                ts_node.size() > 0)
            {
                return ts_node[
                    ts_node.size() - 1
                ].as<double>();
            }
        }
        catch (...)
        {
            // Use fallback.
        }

        return fallback_seconds;
    }

    // =========================================================================
    // INTERRUPTIBLE SLEEP
    // =========================================================================

    bool interruptible_sleep(double seconds)
    {
        using namespace std::chrono;

        const auto step =
            milliseconds(100);

        auto remaining =
            duration_cast<milliseconds>(
                duration<double>(seconds));

        while (remaining.count() > 0)
        {
            if (g_abort_sequence.load())
            {
                return true;
            }

            auto this_step =
                std::min(step, remaining);

            std::this_thread::sleep_for(
                this_step);

            remaining -= this_step;
        }

        return g_abort_sequence.load();
    }

    // =========================================================================
    // CONNECT
    // =========================================================================

    void cmd_connect()
    {
        if (g_dds_connected.load())
        {
            send(
                R"({"status":"already_connected"})"
            );

            return;
        }

        // ---------------------------------------------------------------------
        // Initialize Unitree DDS
        // ---------------------------------------------------------------------

        unitree::robot::ChannelFactory::Instance()->Init(
            0,
            g_network_iface);


        g_lowstate_sub =
            std::make_shared<
                unitree::robot::go2::subscription::LowState>();

        // ---------------------------------------------------------------------
        // Mark DDS as connected
        // ---------------------------------------------------------------------

        g_dds_connected.store(true);

        send(
            R"({"status":"dds_connected"})"
        );

        // ---------------------------------------------------------------------
        // Start digital twin stream
        // ---------------------------------------------------------------------

        if (!g_stream_run.load())
        {
            g_stream_run.store(true);

            g_stream_thread =
                std::thread(stream_state_loop);
        }

        send(
            R"({"status":"twin_stream_started"})"
        );
    }

    // =========================================================================
    // RUN WALKING POLICY
    // =========================================================================

    void cmd_run_policy()
    {
        std::lock_guard<std::mutex> lock(
            g_fsm_mutex);

        if (!g_dds_connected.load())
        {
            send(
                R"({"status":"error","detail":"dds_not_connected"})"
            );

            return;
        }

        if (g_fsm_running.load())
        {
            send(
                R"({"status":"already_running"})"
            );

            return;
        }

        // ---------------------------------------------------------------------
        // Release the built-in sport service so we can publish rt/lowcmd.
        // NOTE: the robot goes limp at this point - start from sitting/lying.
        // ---------------------------------------------------------------------

        if (!release_sport_mode())
        {
            return;
        }

        if (!init_fsm_state())
        {
            restore_sport_mode();

            send(
                R"({"status":"error","detail":"fsm_init_failed"})"
            );

            return;
        }

        g_fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);

        g_fsm->start();

        g_fsm_running.store(true);

        send(R"({"status":"fsm_started"})");

        send(R"({"status":"info","detail":"Press [L2 + A] on the controller to enter FixStand, then [Start] to run the velocity policy."})");
    }

    // =========================================================================
    // GRACEFUL EXIT
    // =========================================================================

    void run_graceful_exit()
    {
        struct Step
        {
            int id;
            const char* name;
        };

        std::vector<Step> sequence;


        int start_id;

        {
            std::lock_guard<std::mutex> lock(
                g_fsm_mutex);

            if (!g_fsm)
            {
                g_exit_in_progress.store(false);

                send(
                    R"({"status":"error","detail":"fsm_missing"})"
                );

                return;
            }

            start_id =
                g_fsm->getCurrentStateId();
        }


        switch (start_id)
        {
            case kVelocityStateId:

                sequence =
                {
                    {
                        kFixStandStateId,
                        "FixStand"
                    },
                    {
                        kCrouchStateId,
                        "Crouch"
                    }
                };

                break;

            case kFixStandStateId:

                sequence =
                {
                    {
                        kCrouchStateId,
                        "Crouch"
                    }
                };

                break;

            case kCrouchStateId:

                sequence = {};

                break;

            default:

                sequence = {};

                break;
        }


        for (const auto& step : sequence)
        {
            if (g_abort_sequence.load())
            {
                send(
                    R"({"status":"exit_aborted"})"
                );

                g_exit_in_progress.store(false);

                return;
            }

            {
                std::lock_guard<std::mutex> lock(
                    g_fsm_mutex);

                if (!g_fsm)
                {
                    g_exit_in_progress.store(false);

                    send(
                        R"({"status":"error","detail":"fsm_missing_during_exit"})"
                    );

                    return;
                }

                g_fsm->requestTransition(
                    step.id);
            }

            send(
                std::string(
                    R"({"status":"exit_step","detail":")") +
                step.name +
                R"("})"
            );

            double wait_s = 0.5;

            if (std::string(step.name) ==
                "FixStand")
            {
                wait_s =
                    transition_duration_seconds(
                        "FixStand",
                        2.0) +
                    0.5;
            }
            else if (
                std::string(step.name) ==
                "Crouch")
            {
                wait_s =
                    transition_duration_seconds(
                        "Crouch",
                        3.0) +
                    0.5;
            }

            if (interruptible_sleep(wait_s))
            {
                send(
                    R"({"status":"exit_aborted"})"
                );

                g_exit_in_progress.store(false);

                return;
            }
        }

        send(
            R"({"status":"exit_complete"})"
        );


        {
            std::lock_guard<std::mutex> lock(
                g_fsm_mutex);

            g_fsm.reset();

            // Tear down our lowcmd publisher so it can't conflict with the
            // sport service. It is recreated in init_fsm_state() next run.
            FSMState::lowcmd.reset();

            g_fsm_running.store(false);
        }

        send(
            R"({"status":"fsm_unloaded"})"
        );

        // ---------------------------------------------------------------------
        // Hand control back to the built-in sport service.
        // Give our lowcmd publishing a moment to fully stop first.
        // ---------------------------------------------------------------------

        std::this_thread::sleep_for(
            std::chrono::milliseconds(500));

        restore_sport_mode();

        g_exit_in_progress.store(false);
    }

    // =========================================================================
    // EXIT WALKING POLICY
    // =========================================================================

    void cmd_exit_policy()
    {
        std::lock_guard<std::mutex> lock(
            g_fsm_mutex);

        if (!g_fsm_running.load() ||
            !g_fsm)
        {
            send(
                R"({"status":"error","detail":"fsm_not_running"})"
            );

            return;
        }

        if (g_exit_in_progress.load())
        {
            send(
                R"({"status":"error","detail":"exit_already_in_progress"})"
            );

            return;
        }

        g_abort_sequence.store(false);

        g_exit_in_progress.store(true);

        send(
            R"({"status":"exit_requested"})"
        );

        std::thread(
            run_graceful_exit).detach();
    }

    // =========================================================================
    // EMERGENCY STOP
    // =========================================================================

    void cmd_estop()
    {
        g_abort_sequence.store(true);

        {
            std::lock_guard<std::mutex> lock(
                g_fsm_mutex);

            if (g_fsm_running.load() &&
                g_fsm)
            {
                g_fsm->requestTransition(
                    kPassiveStateId);
            }
        }

        send(
            R"({"status":"estop_triggered"})"
        );
    }

    // =========================================================================
    // STOP DIGITAL TWIN
    // =========================================================================

    void stop_twin_stream()
    {
        g_stream_run.store(false);

        if (g_stream_thread.joinable())
        {
            g_stream_thread.join();
        }

        g_lowstate_sub.reset();
        g_twin_state.reset();
    }
}

// ==============================================================================
// FSM INITIALIZATION
// ==============================================================================

bool init_fsm_state()
{
    auto lowcmd_sub =
        std::make_shared<
            unitree::robot::go2::subscription::LowCmd>();

    usleep(
        0.2 * 1e6);

    if (!lowcmd_sub->isTimeout())
    {
        spdlog::critical(
            "\033[1;31mThe other process is using the lowcmd channel, "
            "please close it first.\033[0m");

        // Do not call shutdown() here: the websocket process must stay alive.
        return false;
    }

    FSMState::lowcmd =
        std::make_unique<LowCmd_t>();

    FSMState::lowstate =
        std::make_shared<LowState_t>();

    spdlog::info(
        "Waiting for connection to robot...");

    FSMState::lowstate->
        wait_for_connection();

    spdlog::info(
        "Connected to robot.");

    return true;
}

// ==============================================================================
// MAIN
// ==============================================================================

int main(
    int argc,
    char** argv)
{
    // --------------------------------------------------------------------------
    // Load parameters
    // --------------------------------------------------------------------------

    auto vm =
        param::helper(
            argc,
            argv);

    g_network_iface =
        vm["network"].as<std::string>();

    std::cout
        << " --- Unitree Robotics --- \n";

    std::cout
        << "     Go2 Controller \n";

    std::cout.flush();

    // --------------------------------------------------------------------------
    // websocketd initial status
    // --------------------------------------------------------------------------

    send(
        R"({"status":"ready"})"
    );

    // --------------------------------------------------------------------------
    // Command loop
    // --------------------------------------------------------------------------

    std::string line;

    while (std::getline(
        std::cin,
        line))
    {
        if (line == "connect")
        {
            cmd_connect();
        }
        else if (line == "run_policy")
        {
            cmd_run_policy();
        }
        else if (line == "exit_policy")
        {
            cmd_exit_policy();
        }
        else if (line == "estop")
        {
            cmd_estop();
        }
        else if (!line.empty())
        {
            send(
                R"({"status":"error","detail":"unknown_command"})"
            );
        }
    }

    // --------------------------------------------------------------------------
    // Shutdown
    // --------------------------------------------------------------------------

    stop_twin_stream();

    {
        std::lock_guard<std::mutex> lock(
            g_fsm_mutex);

        g_fsm.reset();

        FSMState::lowcmd.reset();

        g_fsm_running.store(false);
    }

    // Make sure the sport service is running again if we released it
    // (e.g. websocket closed while the policy was active).
    restore_sport_mode();

    return 0;
}
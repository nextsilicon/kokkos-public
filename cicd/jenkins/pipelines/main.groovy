@Library('nextci@master') _

import groovy.transform.Field

// This string will be in every comment written by Jenkins.
// Jenkins will also delete any comments written by it before adding.
@Field String GITHUB_COMMENT_UNIQUE_ID = 'PR-head run'

// These are the labels on the PR used to trigger Jenkins (CI:PR-HEAD runs
// the PR-head suite, CI:SKIP-PR-HEAD reports success without building).
// They are set by .github/workflows/pull-request-trigger.yml or manually.
// When Jenkins is triggered, it will remove the label,
// so people may trigger next run by adding it back.
@Field String GITHUB_LABEL_REGEX = 'CI:(SKIP-)?PR-HEAD'
@Field String GITHUB_SKIP_LABEL = 'CI:SKIP-PR-HEAD'

@Field String JOB_TYPE = ""

@Field def ALL_TEST_SUITES = [
    // suite_name to is_maverick_needed mapping
    prhead:   false,
    pre_merge: true,
    nightly01: true,
    nightly02: true,
    nightly03: true,
    nightly04: true,
    nightly05: true,
    nightly06: true,
    nightly07: true,
    nightly08: true,
    nightly09: true,
    nightly_death: true,
    nightly01_kernels: true,
    nightly02_kernels: true,
    incremental: true,
]

@Field def TEST_SUITES_TO_RUN_NOW = []

def doStages(String PLATFORM, String BUILD_TYPE, String TEST_SUITE, Boolean withMaverick) {
    String permissionCommand = withMaverick ? 'sudo' : ''
    String noHardwareFlag = withMaverick ? '' : '--no-hardware'
    // This function does scripted pipeline.
    // It's a series of `stage` directives.
    stage('Checkout repo') {
        sh "${permissionCommand} rm -rf ${NEXT_HOME}"
        sh "${permissionCommand} mkdir -p ${NEXT_HOME} || true"
        def scm_object = checkout scm
    }
    println "After 'Checkout repo' stage"

    if (env.CHANGE_ID) {
        stage('Pre-Commit') {
            String prekTag = 'v0.3.11'
            String prekSha256 = 'fef7814b5a655b651b308bd8a56459a511b26a32d554a56df61922c69206c85b'
            String prekUrl = "https://github.com/j178/prek/releases/download/${prekTag}/prek-x86_64-unknown-linux-gnu.tar.gz"
            String prekBinDir = "${env.WORKSPACE}/.local/bin"
            sh label: "Install prek ${prekTag}", script: """
                mkdir -p ${prekBinDir}
                curl -sSfL ${prekUrl} | tar -xz --strip-components=1 -C ${prekBinDir} prek-x86_64-unknown-linux-gnu/prek
                echo "${prekSha256}  ${prekBinDir}/prek" | sha256sum --check --strict
            """
            sh label: 'prek run', script: "export PATH=${prekBinDir}:\${PATH} && prek run --from-ref origin/${env.CHANGE_TARGET} --to-ref HEAD"
        }
        println "After 'Pre-Commit' stage"
    }

    // String toolchain_version = ''
    String runtime_version = ''

    stage('Get versions') {
        String runtime_version_file = './RUNTIME_VERSION'
        if (fileExists(runtime_version_file)) {
            runtime_version = readFile file: runtime_version_file
            runtime_version = runtime_version.trim()
        } else {
            error "${runtime_version_file} does not exist"
        }
        //println "toolchain_version is ${toolchain_version}"
        println "runtime_version is ${runtime_version}"
    }

    stage('Download and Install sw-kit') {
        // Grab the newest nightly sw-kit built from nextutils master.
        // Skip broken- and ai- prefixed kits; accept unstable-, untested-, stable-, verified-.
        // Selection is by the trailing build id
        sh label: "Downloading latest sw-kit for ${PLATFORM}, version ${runtime_version}",
           script: """
        latest_kit=\$(cing-artifactory search -pattern 'generic-repo/nextsilicon-files/swkits/nightly/${PLATFORM}/${runtime_version}/*next-sw-kit-${PLATFORM}-${runtime_version}-*.sh' 2>&1 \\
            | grep -oE '[^ ]*next-sw-kit-[^ ]*\\.sh' \\
            | grep -vE '/(broken|ai)-' \\
            | sed -E 's/.*-([0-9]+)\\.sh\$/\\1 &/' \\
            | sort -n | tail -1 | cut -d' ' -f2)
        if [ -z "\${latest_kit}" ]; then
            echo "No non-broken sw-kit found for version ${runtime_version}"
            exit 1
        fi
        echo "Latest sw-kit is \${latest_kit}"
        cing-artifactory search -pattern "\${latest_kit}" -download
        """

        sh label: "Installing sw-kit for ${PLATFORM}",
           script: "${permissionCommand} bash ./*next-sw-kit*${runtime_version}*.sh ${noHardwareFlag}"
    }
    println "After 'Download and Install sw-kit' stage"

    stage('Build') {
        def debug_or_release = ''
        if (BUILD_TYPE == 'Debug') { debug_or_release = '--debug'}
        sh label: "Running build", script: "./build.sh --uvm --benchmarks --tests ${debug_or_release}"
    }
    println "After 'Build' stage"

    if (TEST_SUITE == 'prhead') {
        stage('Test PR head without Maverick') {
            try {
                sh label: "Running tests", script: "./test.sh"
            } finally {
                junit '**/test-results.xml'
            }
        }
    } else {
        String stageName = (withMaverick) ? 'Test on Maverick' : 'Test without Maverick'
        stage(stageName) {
            try {
                sh label: "Running tests",
                    script: "./core/unit_test/nextsilicon/scripts/test.sh --suite ${TEST_SUITE}"
            } catch (Exception e) {
                unstable "Some tests failed"
            } finally {
                junit testResults: 'core/unit_test/nextsilicon/test_results/*results.xml',
                    allowEmptyResults: true,
                    stdioRetention: 'ALL'
            }
            String artifactsDir = "${env.WORKSPACE}/core/unit_test/nextsilicon/test_results/"
            String artifactsFile = "artifacts-${TEST_SUITE}.tar.gz"
            if (fileExists(artifactsDir)) {
                sh "ls -lR ${artifactsDir}"

                sh label: "Create artifacts file",
                    script: """tar -czvf ${artifactsFile} ${artifactsDir}"""

            } else {
               error "${artifactsDir} does not exists"
            }

            if (fileExists(artifactsFile)) {
                try {
                    sh label: "Cing exec artifactory upload",
                        script: """
                        cing-artifactory upload \
                        -src-artifact ${artifactsFile} \
                        -dst-artifact generic-repo/file-server/jenkins/build-archives/${env.JOB_NAME}/${env.BUILD_ID}/${artifactsFile}
                    """
                } catch (Exception e) {
                   error "Caught ${e.toString()}"
                }
            }
            sh "cat core/unit_test/nextsilicon/test_results/*results.xml"
        }
    }
    println "After 'Test' stage"
}

def runWithMaverick(String PLATFORM, String BUILD_TYPE, String TEST_SUITE, String idx) {
    def slurmName = "slurm-client01.il.nextsilicon.com"
    def slurmPartition = "cloud"
    def slurmReservation = ""
    def customWorkspace = '/local/users/jenext/JENKINS/'

    println "==================== SETUP FROM HERE ON ===================="
    nextK8s.kubeWrapperSingleContainer("${BUILD_TAG}-helper") {
        println "==================== SETUP FINISHED ===================="
        slurmWrapper(slurmName, slurmPartition, "1", "8:00:00",
                true, "", false, false, true, "jenext",
                customWorkspace, slurmReservation, false, "", idx) {
            doStages(PLATFORM, BUILD_TYPE, TEST_SUITE, true) // withMaverick = true
        }
    }
}

def runWithoutMaverick(String PLATFORM, String BUILD_TYPE, String TEST_SUITE, String idx) {
    def osImage = "${env.JFROG_CONTAINER_REGISTRY}/nextbuilder-${PLATFORM}:${env.NEXTBUILDER_IMAGE_TAG}"
    def jobPrefix = "${BUILD_TAG}-${PLATFORM}"
    def label = "${BUILD_TAG}-${PLATFORM}-${UUID.randomUUID().toString()}"

    def customWorkspace = "/home/jenkins/agent/workspace/nextutils"
    String cpuRequest = BUILD_TYPE == 'Debug' ? "36" : "24"
    String cpuLimit = BUILD_TYPE == 'Debug' ? "36" : "24"
    // Debug builds get a much higher memory limit because they run clang-tidy, to avoid OOM [DO-2119]
    String memRequest = BUILD_TYPE == 'Debug' ? "240" : "180"
    String memLimit = BUILD_TYPE == 'Debug' ? "240" : "180"
    String cingVersion = 'main'

    println "==================== SETUP FROM HERE ON ===================="
    nextK8s.kubeWrapperSingleContainer(jobPrefix, osImage, cpuRequest, memRequest,
            cpuLimit, memLimit, cingVersion) {
        println "==================== SETUP FINISHED ===================="
        doStages(PLATFORM, BUILD_TYPE, TEST_SUITE, false) // withMaverick = false
    }
}

def prepareStage(String PLATFORM, String BUILD_TYPE, String TEST_SUITE, String idx) {
    // this function will return a functor that you can put inside
    // a Map and then pass to `parallel` directive.

    def stage = {
        def with_maverick = ALL_TEST_SUITES[TEST_SUITE]
        println "prepareStage: with_maverick is ${with_maverick}"
        if (with_maverick) {
            // Run with Maverick: Build + Test
            stage("${BUILD_TYPE} on ${PLATFORM} with Maverick") {
                runWithMaverick(PLATFORM, BUILD_TYPE, TEST_SUITE, idx)
            }
        } else {
            // Run without Maverick: Build only
            stage("${BUILD_TYPE} on ${PLATFORM} without Maverick") {
                runWithoutMaverick(PLATFORM, BUILD_TYPE, TEST_SUITE, idx)
            }
        }
    }
    return stage
}

def setPrHeadOutcomeComment() {
    def body = """${GITHUB_COMMENT_UNIQUE_ID} has finished, status is `${currentBuild.currentResult}`.\nSee [${env.JOB_NAME}-#${env.BUILD_ID}](${env.BUILD_URL}) for more info."""
    if (JOB_TYPE == 'skip-pr-head') {
        body = """${GITHUB_COMMENT_UNIQUE_ID} was skipped (label `${GITHUB_SKIP_LABEL}`), status is `${currentBuild.currentResult}`.\nSee [${env.JOB_NAME}-#${env.BUILD_ID}](${env.BUILD_URL}) for more info."""
    }
    github.deleteOlderJenkinsComments(pullRequest, GITHUB_COMMENT_UNIQUE_ID)
    pullRequest.comment(body)
}

def setPrHeadStartComment() {
    def label_removed = github.removeCiLabel(pullRequest, GITHUB_LABEL_REGEX)
    def label_removal_announcement = label_removed ? "Label `${env.STARTED_BY_LABEL ?: 'CI:PR-HEAD'}` removed, " : ""

    def body = """${label_removal_announcement}${GITHUB_COMMENT_UNIQUE_ID} has started.\nSee [${env.JOB_NAME}-#${env.BUILD_ID}](${env.BUILD_URL}) for more info."""
    github.deleteOlderJenkinsComments(pullRequest, GITHUB_COMMENT_UNIQUE_ID)
    pullRequest.comment(body)
}

def setJobType() {
    trigger.checkForTrigger()
    println "STARTED_BY is ${env.STARTED_BY}"

    def description = []
    if (env.STARTED_BY == 'timer') {
        JOB_TYPE = 'cyclic'
        description += "kokkos nightly"
    }

    if (env.CHANGE_ID && env.STARTED_BY == 'scm') {
        JOB_TYPE = 'pr-head'
        description += "PR-${env.CHANGE_ID}"
    }
    if (env.CHANGE_ID && env.STARTED_BY == 'user') {
        JOB_TYPE = 'pr-head'
        description += "Started by: `${env.STARTED_BY_USER}`"
    }
    if (env.CHANGE_ID && env.STARTED_BY == 'label') {
        JOB_TYPE = (env.STARTED_BY_LABEL == GITHUB_SKIP_LABEL) ? 'skip-pr-head' : 'pr-head'
        description += "PR-${env.CHANGE_ID}, started by label: `${env.STARTED_BY_LABEL}`"
    }

    if (env.STARTED_BY == 'comment') {
        JOB_TYPE = 'comment-tests'
        description += "Started with: `${env.STARTED_BY_COMMENT}`"
    }
    currentBuild.description = description.join(', ')
}

def prepareSpec() {
    if (JOB_TYPE == "cyclic") {
        specForCyclic()
        return
    } else if (JOB_TYPE == "comment-tests") {
        specForComments()
        return
    } else if (JOB_TYPE == "pr-head") {
        specForPRHead()
        return
    } else if (JOB_TYPE == "skip-pr-head") {
        // Only non-source files changed, nothing to build or test.
        TEST_SUITES_TO_RUN_NOW = []
        return
    }

    error "The spec of what to run hasn't been defined yet for this job type (`${JOB_TYPE}`)"
}

def specForPRHead() {
    TEST_SUITES_TO_RUN_NOW = [
        'prhead'
    ]
}

def specForCyclic() {
    // only one nightly run with all "nightly*" for now
    TEST_SUITES_TO_RUN_NOW = [
        "nightly01",
        "nightly02",
        "nightly03",
        "nightly04",
        "nightly05",
        "nightly06",
        "nightly07",
        "nightly08",
        "nightly09",
        "nightly_death",
    ]
}

def specForComments() {
    if (JOB_TYPE != "comment-tests") { return }
    def report_lines = []
    def this_build_comments_set = getSpecFromComment(env.STARTED_BY_COMMENT) as Set

    for (def one_command in this_build_comments_set) {
        println "processing ${one_command}"
        if (ALL_TEST_SUITES.keySet().contains(one_command)) {
            println "adding ${one_command}"
            TEST_SUITES_TO_RUN_NOW += one_command
        }
    }
}


def getSpecFromComment(String commentBody) {
    def report_lines = []
    report_lines += "Processing comment: ```${commentBody}```"
    def ret_value = []

    def regex = /(?i)\[ci-tests-([ A-Za-z0-9_-]+)\]/
    def matcher = ( commentBody =~ regex )
    if (matcher.find()) {
        matcher.each { this_match ->
            def test_spec = this_match[1].toLowerCase()
            report_lines += "Discovered `${test_spec}` inside `${this_match[0]}`"
            ret_value += test_spec
        }
    }
    matcher = null
    if (report_lines) { println report_lines.join("\n") }
    return ret_value
}


@Field
String nightly_cron = ''
// Nightly runs moved to nextutils NIGHTLY_EXPENSIVE_NR_GROUP
println "nightly_cron: ${nightly_cron}"

@Field
def THE_STAGES = [:].asSynchronized()

pipeline {
    agent none

    environment {
        NEXT_HOME = "/opt/nextsilicon"
        PIP_QUIET = 'true' // makes any pip invocation as if --quiet passed
        PYTHONNOUSERSITE = "1" // fix for NFS getting stuck
    }

    triggers {
        cron(nightly_cron)
    }

    options {
        timestamps()
        ansiColor('xterm')
        buildDiscarder(logRotator(artifactDaysToKeepStr: '7',
            artifactNumToKeepStr: '',
            daysToKeepStr: '30',
            numToKeepStr: '60'))

        disableConcurrentBuilds(abortPrevious: env.CHANGE_ID ? true : false)
        // timeout(time: env.CHANGE_ID ? 3 : 10, unit: 'HOURS')
        timeout(time: env.CHANGE_ID ? 10 : 10, unit: 'HOURS') // DONOTMERGE

    }

    stages {
        stage('Prepare') {
            steps {
                script {
                    setJobType()
                    prepareSpec()

                    println "TEST_SUITES_TO_RUN_NOW is ${TEST_SUITES_TO_RUN_NOW}"

                    if (env.CHANGE_ID) { setPrHeadStartComment() }

                    def axes = [
                        PLATFORM : ['rocky-9'],
                        BUILD_TYPE: ['Release',],
                        TEST_SUITE: TEST_SUITES_TO_RUN_NOW,
                    ]
                    println "axes: ${axes}"

                    axes.values().combinations().eachWithIndex { combo, idx ->
                        def PLATFORM = combo[0]
                        def BUILD_TYPE = combo[1]
                        def TEST_SUITE = combo[2]
                        println "`combo`=${combo}, idx=${idx}, building ${BUILD_TYPE} on ${PLATFORM} platform with ${TEST_SUITE}"
                        THE_STAGES["${BUILD_TYPE}/${PLATFORM}/${TEST_SUITE}"] = prepareStage(PLATFORM, BUILD_TYPE, TEST_SUITE, idx.toString())
                    }
                }
            }
        }
        stage('Build & Test') {
            steps {
                script {
                    if (THE_STAGES) {
                        parallel THE_STAGES
                    } else {
                        echo "No test suites to run, skipping build and test."
                    }
                }
            }
        }
    }

    post {
        always {
            script {
                if (env.CHANGE_ID) { setPrHeadOutcomeComment() }
            }
        }
        success {
            println "kokkos build and test completed successfully"
        }
        failure {
            println "kokkos build or test failed"
        }
    }
}

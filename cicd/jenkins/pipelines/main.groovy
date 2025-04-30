@Library('nextci@master') _

import groovy.transform.Field
import org.nextsilicon.Builder

@Field String NEXT_HOME = '/opt/nextsilicon/'

// This string will be in every comment written by Jenkins.
// Jenkins will also delete any comments written by it before adding.
@Field String GITHUB_COMMENT_UNIQUE_ID = 'PR-head run'

// This is the label on the PR used to trigger Jenkins.
// When Jenkins is triggered, it will remove the label,
// so people may trigger next run by adding it back.
@Field String GITHUB_LABEL_REGEX = 'ci-pr-head'


def doStages(String PLATFORM, String BUILD_TYPE) {
    // This function does scripted pipeline.
    // It's a series of `stage` directives.
    stage('Checkout repo') {
        sh script: "rm -rf ${NEXT_HOME}; mkdir -p ${NEXT_HOME}"
        Builder builder = new Builder(ctx: this)
        builder.checkoutRepo(env.BRANCH_NAME, env.BRANCH_NAME)
    }
    println "After 'Checkout repo' stage"

    String toolchain_version = ''
    String runtime_version = ''

    stage('Get versions') {
        String toolchain_version_file = './TOOLCHAIN_VERSION'
        if (fileExists(toolchain_version_file)) {
            toolchain_version = readFile file: toolchain_version_file
            toolchain_version = toolchain_version.trim()
        } else {
            error "${toolchain_version_file} does not exist"
        }
        String runtime_version_file = './RUNTIME_VERSION'
        if (fileExists(runtime_version_file)) {
            runtime_version = readFile file: runtime_version_file
            runtime_version = runtime_version.trim()
        } else {
            error "${runtime_version_file} does not exist"
        }
        println "toolchain_version is ${toolchain_version}, runtime_version is ${runtime_version}"
    }

    stage('Download toolchain') {
        sh label: "Downloading nextllvm-project package for ${PLATFORM}",
           script: """
        cing-artifactory search -pattern 'generic-repo/nextsilicon-files/nextllvm/${PLATFORM}/*nextllvm-${toolchain_version}*rpm' -latest -download
        """
    }
    println "After 'Download toolchain' stage"

    stage('Install toolchain') {
        sh label: "Installing nextllvm-project package for ${PLATFORM}",
           script: "rpm -Uvh nextllvm-${toolchain_version}*.rpm"
    }
    println "After 'Install toolchain' stage"

    stage('Download runtime') {
        sh label: "Downloading runtime package for ${PLATFORM}",
           script: """
        cing-artifactory search -pattern 'generic-repo/nextsilicon-files/nextutils/${PLATFORM}/master/nextruntime-RelWithDebInfo-${runtime_version}*rpm' -latest -download
        """
    }
    println "After 'Download runtime' stage"

    stage('Install runtime') {
        sh label: "Installing runtime package for ${PLATFORM}",
           script: "rpm -Uvh nextruntime-RelWithDebInfo-${runtime_version}*.rpm"
    }
    println "After 'Install runtime' stage"

    stage('Build') {
        withEnv(["NEXT_HOME=${NEXT_HOME}"]) {
            sh label: "Running build", script: "./build.sh --uvm --benchmarks --tests "
        }
    }
    println "After 'Build' stage"

    stage('Test') {
        withEnv(["NEXT_HOME=${NEXT_HOME}"]) {
            try {                
                sh label: "Running tests", script: "./test.sh"
                junit '**/test-results.xml'
            } catch (Exception e) {
                junit '**/test-results.xml'
            }
        }
    }
    
    println "After 'Test' stage"
}

def doOnePathWork(String PLATFORM, String BUILD_TYPE) {
    // this funtion does all the work for a given PLATFORM/BUILD_TYPE combo
    stage("${BUILD_TYPE} on ${PLATFORM}") {
        doStages(PLATFORM, BUILD_TYPE)
    }
}

def prepareStage(String PLATFORM, String BUILD_TYPE) {
    // this function will return a functor that you can put inside
    // a Map and then pass to `parallel` directive.
    def osImage = "${env.JFROG_CONTAINER_REGISTRY}/nextbuilder-${PLATFORM}:${env.NEXTBUILDER_IMAGE_TAG}"
    def jobPrefix = "${BUILD_TAG}-${PLATFORM}"
    def label = "${BUILD_TAG}-${PLATFORM}-${UUID.randomUUID().toString()}"
    // def cloud = "k8s-prod"
    // def namespace = "jenkins"
    def customWorkspace = "/home/jenkins/agent/workspace/nextutils"
    String cpuRequest = BUILD_TYPE == 'Debug' ? "36" : "8"
    String cpuLimit = BUILD_TYPE == 'Debug' ? "36" : "8"
    // Debug builds get a much higher memory limit because they run clang-tidy, to avoid OOM [DO-2119]
    String memRequest = BUILD_TYPE == 'Debug' ? "240" : "80"
    String memLimit = BUILD_TYPE == 'Debug' ? "240" : "80"
    String cingVersion = 'main'

    def stage = {
        println "==================== SETUP FROM HERE ON ===================="
        nextK8s.kubeWrapperSingleContainer(jobPrefix, osImage, cpuRequest, memRequest,
            cpuLimit, memLimit, cingVersion) {
            println "==================== SETUP FINISHED ===================="
            doOnePathWork(PLATFORM, BUILD_TYPE)
        }
    }
    return stage
}

def setPrHeadOutcomeComment() {
    def body = """${GITHUB_COMMENT_UNIQUE_ID} has finished, status is `${currentBuild.currentResult}`.\nSee [${env.JOB_NAME}-#${env.BUILD_ID}](${env.BUILD_URL}) for more info."""
    github.deleteOlderJenkinsComments(pullRequest, GITHUB_COMMENT_UNIQUE_ID)
    pullRequest.comment(body)
}

def setPrHeadStartComment() {
    def label_removed = github.removeCiLabel(pullRequest, GITHUB_LABEL_REGEX)
    def label_removal_announcement = label_removed ? "Label `${GITHUB_LABEL_REGEX}` removed, " : ""

    def body = """${label_removal_announcement}${GITHUB_COMMENT_UNIQUE_ID} has started.\nSee [${env.JOB_NAME}-#${env.BUILD_ID}](${env.BUILD_URL}) for more info."""
    github.deleteOlderJenkinsComments(pullRequest, GITHUB_COMMENT_UNIQUE_ID)
    pullRequest.comment(body)
}

pipeline {
    agent none
    options {
        timestamps()
        ansiColor('xterm')
        buildDiscarder(logRotator(artifactDaysToKeepStr: '7',
            artifactNumToKeepStr: '1',
            daysToKeepStr: '30',
            numToKeepStr: '60'))

        disableConcurrentBuilds(abortPrevious: true)
        timeout(time: 3, unit: 'HOURS')
    }
    stages {
        stage('Build & Test') {
            steps {
                script {
                    if (env.CHANGE_ID) { setPrHeadStartComment() }

                    def axes = [
                        PLATFORM : ['rocky-9'], // or use getCurrentPlatforms() that can be created in a shared library
                        BUILD_TYPE: ['Debug',] // 'Release']
                    ]

                    def stages = [:].asSynchronized()

                    axes.values().combinations().each {
                        def PLATFORM = it[0], BUILD_TYPE = it[1]
                        println "`it` is ${it}, and here we go build ${it[1]} on ${it[0]} platform"
                        stages["${BUILD_TYPE} on ${PLATFORM}"] = prepareStage(PLATFORM, BUILD_TYPE)
                    }
                    parallel stages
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
    }
}


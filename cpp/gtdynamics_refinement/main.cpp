// Policy-centered kinematic refinement. Actual upstream GTDynamics joints/FK
// and joint-limit factors, with DML-specific tracking and deviation objectives.
// This does not model contact, dynamics, collision or execution tracking.
#include <gtdynamics/universal_robot/Link.h>
#include <gtdynamics/universal_robot/RevoluteJoint.h>
#include <gtdynamics/factors/JointLimitFactorVector.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/inference/Symbol.h>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace gtsam;
using namespace gtdynamics;
using Q = Vector;

static double number() {
  double v;
  if (!(std::cin >> v) || !std::isfinite(v))
    throw std::runtime_error("invalid or missing finite input");
  return v;
}
static Q vector7() { Q v(7); for (int j=0;j<7;++j) v(j)=number(); return v; }
static Pose3 pose() {
  Matrix4 T; for(int i=0;i<4;++i) for(int j=0;j<4;++j) T(i,j)=number();
  return Pose3(T);
}

struct Model {
  std::vector<LinkSharedPtr> links;
  std::vector<JointSharedPtr> joints;
  Q reference;
  Pose3 tool;
  Pose3 fk(const Q& q, Matrix* J=nullptr) const {
    if(q.size()!=7) throw std::runtime_error("expected seven joints");
    Pose3 T=links.front()->bMcom();
    Matrix jac=Matrix::Zero(6,7);
    for(int j=0;j<7;++j) {
      Vector6 axis;
      const Pose3 step=joints[j]->parentTchild(q(j)-reference(j),axis);
      jac=step.inverse().AdjointMap()*jac;
      jac.col(j)+=axis;
      T=T.compose(step);
    }
    if(J) *J=tool.inverse().AdjointMap()*jac;
    return T.compose(tool);
  }
};

class Tracking: public NoiseModelFactorN<Q> {
  std::shared_ptr<const Model> model_;
  Pose3 target_;
 public:
  Tracking(Key k, const SharedNoiseModel& noise,
           std::shared_ptr<const Model> m,const Pose3& target)
      :NoiseModelFactorN<Q>(noise,k),model_(m),target_(target) {}
  Vector evaluateError(const Q& q,OptionalMatrixType H=nullptr)const override {
    Matrix J;
    const Pose3 T=model_->fk(q,H?&J:nullptr);
    Matrix3 Hlog;
    const Vector3 rot=Rot3::Logmap(target_.rotation().between(T.rotation()),Hlog);
    Vector6 r; r<<rot,T.translation()-target_.translation();
    if(H) {
      *H=Matrix::Zero(6,7);
      H->topRows(3)=Hlog*J.topRows(3);
      H->bottomRows(3)=T.rotation().matrix()*J.bottomRows(3);
    }
    return r;
  }
};

class Smooth: public NoiseModelFactorN<Q,Q,Q> {
  Q nominal_;
 public:
  Smooth(Key a,Key b,Key c,const SharedNoiseModel& noise,const Q& n)
    :NoiseModelFactorN<Q,Q,Q>(noise,a,b,c),nominal_(n) {}
  Vector evaluateError(const Q&a,const Q&b,const Q&c,
    OptionalMatrixType Ha=nullptr,OptionalMatrixType Hb=nullptr,
    OptionalMatrixType Hc=nullptr)const override {
    if(Ha)*Ha=Matrix::Identity(7,7);
    if(Hb)*Hb=-2*Matrix::Identity(7,7);
    if(Hc)*Hc=Matrix::Identity(7,7);
    return a-2*b+c-nominal_;
  }
};
class InitialSmooth: public NoiseModelFactorN<Q,Q> {
  Q q0_,nominal_;
 public:
  InitialSmooth(Key b,Key c,const SharedNoiseModel& noise,const Q&q0,const Q&n)
    :NoiseModelFactorN<Q,Q>(noise,b,c),q0_(q0),nominal_(n) {}
  Vector evaluateError(const Q&b,const Q&c,OptionalMatrixType Hb=nullptr,
                       OptionalMatrixType Hc=nullptr)const override {
    if(Hb)*Hb=-2*Matrix::Identity(7,7);
    if(Hc)*Hc=Matrix::Identity(7,7);
    return q0_-2*b+c-nominal_;
  }
};

int main() {
 try {
  std::string magic;std::cin>>magic;
  if(magic!="DML_GTD_REFINEMENT_V1")throw std::runtime_error("input version mismatch");
  auto m=std::make_shared<Model>();
  for(int l=0;l<8;++l) {
    auto p=pose();
    m->links.push_back(std::make_shared<Link>(l,"link"+std::to_string(l),
      1.,Matrix3::Identity(),p,p,l==0));
  }
  std::array<Pose3,7> jp;
  for(auto& p:jp)p=pose();
  std::array<Vector3,7> axes;
  for(auto& a:axes)for(int j=0;j<3;++j)a(j)=number();
  m->tool=pose();m->reference=vector7();
  Q lower=vector7(),upper=vector7();
  for(int j=0;j<7;++j) {
    JointParams params;
    params.scalar_limits.value_lower_limit=lower(j);
    params.scalar_limits.value_upper_limit=upper(j);
    m->joints.push_back(std::make_shared<RevoluteJoint>(j,"joint"+std::to_string(j),
       jp[j],m->links[j],m->links[j+1],axes[j],params));
  }
  std::array<Q,7> ref;
  for(auto& q:ref)q=vector7();
  std::array<Pose3,7> targets;
  for(auto& p:targets)p=pose();
  double posSigma=number(),rotSigma=number(),priorSigma=number(),smoothSigma=number(),limitSigma=number();
  const int maxIterations=static_cast<int>(number());
  double tolerance=number();
  std::string mode;std::cin>>mode;
  if(!(posSigma>0&&rotSigma>0&&priorSigma>0&&smoothSigma>0&&limitSigma>0&&maxIterations>0&&tolerance>0))
    throw std::runtime_error("positive objective scales and budget required");
  // FK requests do not need an arbitrary orientation target near a Logmap
  // branch cut. Check the Jacobian locally around the predicted pose instead.
  if(mode=="fk")for(int k=0;k<7;++k)targets[k]=m->fk(ref[k]);
  Vector6 sigmas;sigmas<<Vector3::Constant(rotSigma),Vector3::Constant(posSigma);
  auto trackNoise=noiseModel::Diagonal::Sigmas(sigmas);
  auto priorNoise=noiseModel::Isotropic::Sigma(7,priorSigma);
  auto smoothNoise=noiseModel::Isotropic::Sigma(7,smoothSigma);
  auto limitNoise=noiseModel::Isotropic::Sigma(7,limitSigma);
  NonlinearFactorGraph graph;
  Values initial;
  for(int k=1;k<7;++k) {
    const Key key=Symbol('q',k);initial.insert(key,ref[k]);
    graph.emplace_shared<Tracking>(key,trackNoise,m,targets[k]);
    graph.emplace_shared<PriorFactor<Q>>(key,ref[k],priorNoise);
    graph.emplace_shared<JointLimitFactorVector>(key,limitNoise,lower,upper,Q::Zero(7));
  }
  for(int k=1;k<6;++k) {
    Q mean=ref[k-1]-2*ref[k]+ref[k+1];
    if(k==1)graph.emplace_shared<InitialSmooth>(Symbol('q',1),Symbol('q',2),smoothNoise,ref[0],mean);
    else graph.emplace_shared<Smooth>(Symbol('q',k-1),Symbol('q',k),Symbol('q',k+1),smoothNoise,mean);
  }
  Values result=initial;
  size_t iterations=0;
  double initialError=graph.error(initial);
  if(mode=="solve") {
    LevenbergMarquardtParams p;p.setMaxIterations(maxIterations);
    p.setRelativeErrorTol(tolerance);p.setAbsoluteErrorTol(tolerance);
    LevenbergMarquardtOptimizer optimizer(graph,initial,p);
    result=optimizer.optimize();iterations=optimizer.iterations();
  }else if(mode!="fk")throw std::runtime_error("unknown operation");
  // Numeric finite differences are an independent implementation check of the
  // analytic FK and tracking Jacobians; they do not drive optimization.
  double jacobianMaxError=0;
  for(int k=0;k<7;++k) {
    Matrix analytic;Tracking factor(Symbol('q',1),trackNoise,m,targets[k]);
    factor.evaluateError(ref[k],&analytic);
    for(int j=0;j<7;++j) {
      Q plus=ref[k],minus=ref[k];plus(j)+=1e-6;minus(j)-=1e-6;
      Vector numerical=(factor.evaluateError(plus)-factor.evaluateError(minus))/2e-6;
      jacobianMaxError=std::max(jacobianMaxError,(numerical-analytic.col(j)).cwiseAbs().maxCoeff());
    }
  }
  std::cout<<std::setprecision(17)<<"DML_GTD_REFINEMENT_RESULT_V1\n";
  std::cout<<initialError<<' '<<graph.error(result)<<' '<<iterations<<' '<<jacobianMaxError<<'\n';
  for(int k=0;k<7;++k) {
    Q q=k==0?ref[0]:result.at<Q>(Symbol('q',k));
    for(int j=0;j<7;++j)std::cout<<q(j)<<' ';std::cout<<'\n';
  }
  for(int k=0;k<7;++k) {
    Q q=k==0?ref[0]:result.at<Q>(Symbol('q',k));
    Matrix4 T=m->fk(q).matrix();
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)std::cout<<T(i,j)<<' ';std::cout<<'\n';
  }
  return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
}
